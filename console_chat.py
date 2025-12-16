import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import argparse
import os
import sys
import json
import re
import heapq
import random
from collections import Counter, defaultdict

# =====================================================
# CONFIGURAÇÃO DO DISPOSITIVO
# =====================================================
def get_device():
    if torch.cuda.is_available():
        try:
            print(f"✅ GPU Detectada: {torch.cuda.get_device_name(0)}")
            return "cuda"
        except:
            return "cuda"
    
    # Fallback para DirectML
    try:
        import torch_directml
        if torch_directml.is_available():
            print(f"✅ GPU Detectada (DirectML): {torch_directml.device_name(0)}")
            return torch_directml.device()
    except ImportError:
        pass
        
    # Fallback para MPS
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        print("✅ GPU Detectada (Apple MPS)")
        return "mps"
        
    print("⚠️ Usando CPU (Lento)")
    return "cpu"

DEVICE = get_device()

# =====================================================
# ARQUITETURA DO MODELO (FastMiniLM v6.1)
# =====================================================

class RMSNorm(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))
    def _norm(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
    def forward(self, x):
        return self.weight * self._norm(x.float()).type_as(x)

def precompute_freqs_cis(dim: int, end: int, theta: float = 10000.0):
    inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(end)
    angles = torch.outer(t, inv_freq).float()
    cos = torch.cos(angles).repeat_interleave(2, dim=-1)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1)
    return cos, sin

def apply_rotary_emb(xq, xk, cos, sin):
    T = xq.shape[1]
    cos = cos[:T]
    sin = sin[:T]
    # Reshape for broadcast
    cos = cos.view(1, T, 1, -1)
    sin = sin.view(1, T, 1, -1)
    
    half = xq.shape[-1] // 2
    xq1, xq2 = xq[..., :half], xq[..., half:]
    xk1, xk2 = xk[..., :half], xk[..., half:]
    xq_rot = torch.cat((-xq2, xq1), dim=-1)
    xk_rot = torch.cat((-xk2, xk1), dim=-1)
    xq_out = xq * cos + xq_rot * sin
    xk_out = xk * cos + xk_rot * sin
    return xq_out, xk_out

class CausalSelfAttention(nn.Module):
    def __init__(self, dim, n_head, context_len, dropout=0.1):
        super().__init__()
        assert dim % n_head == 0
        self.n_head = n_head
        self.head_dim = dim // n_head
        self.wq = nn.Linear(dim, dim, bias=False)
        self.wk = nn.Linear(dim, dim, bias=False)
        self.wv = nn.Linear(dim, dim, bias=False)
        self.wo = nn.Linear(dim, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        self.flash = hasattr(torch.nn.functional, 'scaled_dot_product_attention')
        self.register_buffer("bias", torch.tril(torch.ones(context_len, context_len)).view(1, 1, context_len, context_len))

    def forward(self, x, cos=None, sin=None):
        B, T, C = x.shape
        xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        xq = xq.view(B, T, self.n_head, self.head_dim)
        xk = xk.view(B, T, self.n_head, self.head_dim)
        xv = xv.view(B, T, self.n_head, self.head_dim)

        if cos is not None and sin is not None:
            xq, xk = apply_rotary_emb(xq, xk, cos, sin)

        if self.flash:
            xq = xq.transpose(1, 2)
            xk = xk.transpose(1, 2)
            xv = xv.transpose(1, 2)
            out = F.scaled_dot_product_attention(xq, xk, xv, dropout_p=0, is_causal=True)
            out = out.transpose(1, 2).contiguous().view(B, T, C)
        else:
            xq = xq.transpose(1, 2)
            xk = xk.transpose(1, 2)
            xv = xv.transpose(1, 2)
            att = (xq @ xk.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
            att = att.masked_fill(self.bias[:,:,:T,:T] == 0, float('-inf'))
            att = F.softmax(att, dim=-1)
            out = (att @ xv).transpose(1, 2).contiguous().view(B, T, C)
        
        return self.wo(out)

class FeedForward(nn.Module):
    def __init__(self, dim, hidden_dim, dropout=0.1):
        super().__init__()
        self.w1 = nn.Linear(dim, hidden_dim, bias=False)
        self.w2 = nn.Linear(hidden_dim, dim, bias=False)
        self.w3 = nn.Linear(dim, hidden_dim, bias=False)
        self.dropout = nn.Dropout(dropout)
    def forward(self, x):
        return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))

class TransformerBlock(nn.Module):
    def __init__(self, dim, n_head, context_len, dropout=0.1):
        super().__init__()
        self.attention = CausalSelfAttention(dim, n_head, context_len, dropout)
        self.feed_forward = FeedForward(dim, int(dim * 8/3), dropout)
        self.attention_norm = RMSNorm(dim)
        self.ffn_norm = RMSNorm(dim)
    def forward(self, x, cos=None, sin=None):
        h = x + self.attention(self.attention_norm(x), cos=cos, sin=sin)
        out = h + self.feed_forward(self.ffn_norm(h))
        return out

class FastMiniLM(nn.Module):
    def __init__(self, vocab_size, context_len=256, embed_dim=256, n_layers=4, n_heads=4, dropout=0.1):
        super().__init__()
        self.context_len = context_len
        self.tok_embeddings = nn.Embedding(vocab_size, embed_dim)
        self.dropout = nn.Dropout(dropout)
        self.layers = nn.ModuleList([
            TransformerBlock(embed_dim, n_heads, context_len, dropout) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(embed_dim)
        self.output = nn.Linear(embed_dim, vocab_size, bias=False)
        
        self.head_dim = embed_dim // n_heads
        cos, sin = precompute_freqs_cis(self.head_dim, context_len * 2)
        self.register_buffer("freqs_cos", cos)
        self.register_buffer("freqs_sin", sin)

    def forward(self, x):
        B, T = x.shape
        h = self.tok_embeddings(x)
        h = self.dropout(h)
        cos = self.freqs_cos[:T]
        sin = self.freqs_sin[:T]
        for layer in self.layers:
            h = layer(h, cos=cos, sin=sin)
        h = self.norm(h)
        return self.output(h)

# =====================================================
# TOKENIZERS
# =====================================================
class CharTokenizer:
    def __init__(self):
        self.vocab = ['<UNK>', '<PAD>']
        self.stoi = {}
        self.itos = {}
    def encode(self, text):
        return [self.stoi.get(ch, 0) for ch in text]
    def decode(self, tokens):
        return ''.join([self.itos.get(t, '<UNK>') for t in tokens])

class FastBPETokenizer:
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.vocab = ['<UNK>', '<PAD>']
        self.stoi = {}
        self.itos = {}
        self.merges = {}
        self.merge_ranks = {}
    
    def encode(self, text):
        def bpe_encode_word_fast(word):
            symbols = list(word) + ['</w>']
            if not self.merge_ranks: return symbols
            merged = True
            while merged:
                merged = False
                best_rank = float('inf')
                best_pos = -1
                i = 0
                while i < len(symbols) - 1:
                    pair = (symbols[i], symbols[i+1])
                    if pair in self.merge_ranks:
                        rank = self.merge_ranks[pair]
                        if rank < best_rank:
                            best_rank = rank
                            best_pos = i
                    i += 1
                if best_pos != -1:
                    new_token = symbols[best_pos] + symbols[best_pos + 1]
                    symbols = symbols[:best_pos] + [new_token] + symbols[best_pos + 2:]
                    merged = True
            return symbols

        pieces = []
        words = text.split() if text.isascii() else re.findall(r"\S+", text)
        for w in words:
            pieces.extend(bpe_encode_word_fast(w))
        return [self.stoi.get(t, 0) for t in pieces]

    def decode(self, token_ids):
        syms = [self.itos.get(t, '<UNK>') for t in token_ids]
        text = ''.join(syms).replace('</w>', ' ')
        return text.strip()

# =====================================================
# FUNÇÕES DE UTILIDADE
# =====================================================
def load_checkpoint(model_path, device):
    print(f"📥 Carregando modelo: {model_path}")
    
    # Ajuste de segurança para PyTorch novos (weights_only=False para carregar vocabs customizados)
    try:
        if str(device).startswith("privateuseone"):
            # Workaround para DirectML: carregar na CPU primeiro e depois mover
            checkpoint = torch.load(model_path, map_location="cpu", weights_only=False)
        else:
            checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    except TypeError:
        # Fallback para versões antigas do PyTorch que não tem esse argumento
        if str(device).startswith("privateuseone"):
            checkpoint = torch.load(model_path, map_location="cpu")
        else:
            checkpoint = torch.load(model_path, map_location=device)
    
    # Extrair parâmetros
    if 'params' in checkpoint:
        params = checkpoint['params']
    else:
        # Tentar inferir ou usar padrão
        print("⚠️ Parâmetros não encontrados no checkpoint. Usando padrão.")
        params = {'vocab_size': 100, 'context_len': 256, 'embed_dim': 256, 'n_layers': 4, 'n_heads': 4}
    
    # Extrair vocabulário
    tokenizer = None
    if 'tokenizer_vocab' in checkpoint:
        print("📘 Tokenizer BPE encontrado no checkpoint.")
        tokenizer = FastBPETokenizer()
        tokenizer.vocab = checkpoint['tokenizer_vocab']
        tokenizer.merges = checkpoint.get('tokenizer_merges', {})
        tokenizer.merge_ranks = checkpoint.get('tokenizer_merge_ranks', {})
        tokenizer.stoi = {tok: i for i, tok in enumerate(tokenizer.vocab)}
        tokenizer.itos = {i: tok for tok, i in tokenizer.stoi.items()}
        params['vocab_size'] = len(tokenizer.vocab)
    elif 'vocab' in checkpoint:
        print("📘 Tokenizer Char/Simples encontrado.")
        tokenizer = CharTokenizer()
        tokenizer.vocab = checkpoint['vocab']
        tokenizer.stoi = {ch: i for i, ch in enumerate(tokenizer.vocab)}
        tokenizer.itos = {i: ch for ch, i in tokenizer.stoi.items()}
        params['vocab_size'] = len(tokenizer.vocab)
    
    # Instanciar modelo
    model = FastMiniLM(
        vocab_size=params.get('vocab_size', 100),
        context_len=params.get('context_len', 256),
        embed_dim=params.get('embed_dim', 256),
        n_layers=params.get('n_layers', 4),
        n_heads=params.get('n_heads', 4)
    )
    
    # Carregar pesos
    state_dict = checkpoint.get('model_state_dict', checkpoint)
    
    # Remover prefixo _orig_mod (comum em torch.compile)
    new_state_dict = {}
    for k, v in state_dict.items():
        new_k = k.replace("_orig_mod.", "")
        new_state_dict[new_k] = v
        
    try:
        model.load_state_dict(new_state_dict, strict=False)
    except Exception as e:
        print(f"⚠️ Aviso ao carregar pesos: {e}")
        
    model.to(device)
    model.eval()
    
    return model, tokenizer, params

def generate(model, tokenizer, prompt, device, max_new_tokens=100, temperature=0.8, top_k=40, top_p=0.9):
    # Encode
    tokens = tokenizer.encode(prompt)
    x = torch.tensor([tokens], dtype=torch.long, device=device)
    
    generated = []
    
    print("🤖 Bot: ", end="", flush=True)
    
    with torch.no_grad():
        for _ in range(max_new_tokens):
            # Crop context
            ctx_len = model.context_len
            x_cond = x[:, -ctx_len:]
            
            # Forward
            logits = model(x_cond)
            logits = logits[:, -1, :] / temperature
            
            # Top-K
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('Inf')
            
            # Top-P
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = -float('Inf')
                
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append
            x = torch.cat((x, next_token), dim=1)
            
            # Decode token atual
            token_id = next_token.item()
            # char = tokenizer.decode([token_id]) # Decode full often better for BPE
            
            # Simple print (streaming)
            # Para BPE, decodificar token a token pode quebrar chars multibyte, mas ok para teste
            # O ideal é acumular e limpar
            generated.append(token_id)
            
            # Stop condition (EOS)
            if hasattr(tokenizer, 'stoi') and '<EOS>' in tokenizer.stoi:
                if token_id == tokenizer.stoi['<EOS>']:
                    generated.pop() # Remove <EOS> from generated list
                    # Remove <EOS> from context tensor 'x' as well to prevent pollution
                    x = x[:, :-1]
                    break
    
    # Full decode at end for correctness
    final_text = tokenizer.decode(generated)
    print(final_text)
    print("\n")
    return final_text

# =====================================================
# MAIN
# =====================================================
def main():
    parser = argparse.ArgumentParser(description="MiniLM Console Chat")
    parser.add_argument("--model", type=str, required=True, help="Caminho para o checkpoint (.ckpt ou .pt)")
    parser.add_argument("--temp", type=float, default=0.8, help="Temperatura (0.0 a 1.0)")
    parser.add_argument("--topk", type=int, default=40, help="Top-K sampling")
    args = parser.parse_args()
    
    if not os.path.exists(args.model):
        print(f"❌ Erro: Arquivo não encontrado: {args.model}")
        return

    # Load Model
    model, tokenizer, params = load_checkpoint(args.model, DEVICE)
    print(f"✅ Modelo carregado! Vocab: {params.get('vocab_size')}, Contexto: {params.get('context_len')}")
    print("---------------------------------------------------")
    print("💬 Digite 'sair' para encerrar ou 'limpar' para limpar a tela.")
    print("---------------------------------------------------")
    
    # Histórico estruturado: lista de tuplas (user_text, bot_text)
    conversation = []
    
    while True:
        try:
            user_input = input("👤 Você: ")
            
            if user_input.lower() in ["sair", "exit", "quit"]:
                break
            
            if user_input.lower() in ["limpar", "clear", "cls"]:
                conversation = []
                os.system('cls' if os.name == 'nt' else 'clear')
                print("---------------------------------------------------")
                print("💬 Chat limpo (Memória reiniciada).")
                print("---------------------------------------------------")
                continue
            
            # Constrói o prompt com formato explícito de Chat
            # Formato: 
            # User: <msg>
            # Assistant: <resp>
            prompt = ""
            for u, b in conversation:
                prompt += f"User: {u}\nAssistant: {b}\n"
            
            # Adiciona a pergunta atual e o gatilho para o assistente
            prompt += f"User: {user_input}\nAssistant:"
            
            # Debug (opcional, descomentar se necessário)
            # print(f"\n[DEBUG PROMPT]:\n---\n{prompt}\n---\n")
            
            # Gera a resposta
            # Importante: O modelo vai gerar a continuação após "Assistant:"
            response_full = generate(model, tokenizer, prompt, DEVICE, 
                     temperature=args.temp, top_k=args.topk)
            
            # A função generate retorna o texto completo decodificado (prompt + resposta gerada)
            # Precisamos extrair apenas a parte nova
            
            # Se generate retornar APENAS a parte nova (preciso verificar a implementação de generate)
            # Verificando a implementação atual de generate:
            # Ela retorna tokenizer.decode(generated), onde generated acumula apenas os novos tokens.
            # ENTÃO: response_full contém APENAS a resposta gerada.
            
            response = response_full
            
            # Limpeza de Stop Sequences (Alinhado com GUI v6.2)
            # Se o modelo alucinar novos exemplos (Instruction:, User:, etc), cortamos imediatamente.
            stop_sequences = ["Instruction:", "User:", "Input:", "Assistant:"]
            for seq in stop_sequences:
                if seq in response:
                    response = response.split(seq)[0]
            
            # Limpeza de artefatos finais
            response = response.replace("<EOS>", "").strip()
            
            # Se o modelo gerou "Response:" no início (comum em modelos instruction-tuned), removemos
            if response.startswith("Response:"):
                response = response[9:].strip()

            # Atualiza histórico estruturado
            conversation.append((user_input, response))
                     
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"❌ Erro na geração: {e}")

if __name__ == "__main__":
    main()
