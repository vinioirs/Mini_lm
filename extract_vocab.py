import torch
import sys
import os
import re
import heapq
from collections import Counter, defaultdict

# =====================================================
# CLASSE TOKENIZER (Copiada do Notebook/GUI para compatibilidade)
# =====================================================
class FastBPETokenizer:
    def __init__(self, vocab_size=5000):
        self.vocab_size = vocab_size
        self.vocab = ['<UNK>', '<PAD>']
        self.stoi = {}
        self.itos = {}
        self.merges = {}
        self.merge_ranks = {}

    def _pairs_in_word(self, word_ids):
        return [(word_ids[i], word_ids[i+1]) for i in range(len(word_ids)-1)]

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
# FUNÇÃO DE EXTRAÇÃO
# =====================================================
def extract_vocab(ckpt_path):
    print(f"🔍 Analisando checkpoint: {ckpt_path}")
    
    try:
        # Carregar checkpoint
        checkpoint = torch.load(ckpt_path, map_location='cpu')
        
        vocab_list = []
        merges_dict = {}
        merge_ranks_dict = {}
        
        # 1. Tentar extrair listas cruas (formato novo do notebook)
        if isinstance(checkpoint, dict):
            if 'tokenizer_vocab' in checkpoint:
                print("✅ Listas de vocabulário encontradas (tokenizer_vocab)!")
                vocab_list = checkpoint['tokenizer_vocab']
                merges_dict = checkpoint.get('tokenizer_merges', {})
                merge_ranks_dict = checkpoint.get('tokenizer_merge_ranks', {})
            
            # 2. Tentar extrair objeto tokenizer e roubar seus atributos
            elif 'tokenizer' in checkpoint:
                print("✅ Objeto Tokenizer encontrado! Extraindo dados...")
                tok_obj = checkpoint['tokenizer']
                try:
                    vocab_list = tok_obj.vocab
                    merges_dict = tok_obj.merges
                    merge_ranks_dict = getattr(tok_obj, 'merge_ranks', {})
                except AttributeError:
                    print("⚠️ Objeto tokenizer encontrado mas falha ao acessar atributos.")
            
            # 3. Fallback para lista simples
            elif 'vocab' in checkpoint:
                 print("⚠️ Apenas lista 'vocab' encontrada. Tokenização pode ser sub-ótima (sem merges).")
                 vocab_list = checkpoint['vocab']
        
        if not vocab_list:
            print("❌ ERRO: Nenhum vocabulário encontrado neste arquivo.")
            return

        # Reconstruir o objeto FastBPETokenizer
        print(f"🔨 Reconstruindo Tokenizer (Vocab: {len(vocab_list)})...")
        tokenizer = FastBPETokenizer(vocab_size=len(vocab_list))
        tokenizer.vocab = vocab_list
        tokenizer.merges = merges_dict
        
        # Recriar stoi/itos
        tokenizer.stoi = {tok: i for i, tok in enumerate(tokenizer.vocab)}
        tokenizer.itos = {i: tok for tok, i in tokenizer.stoi.items()}
        
        # Recriar merge_ranks se não existir
        if merge_ranks_dict:
            tokenizer.merge_ranks = merge_ranks_dict
        else:
            # Tentar reconstruir ranks a partir da ordem dos merges (se for ordered dict ou lista)
            # Se merges for dict, a ordem de inserção é preservada em Py3.7+
            print("ℹ️ Recalculando merge_ranks a partir dos merges...")
            tokenizer.merge_ranks = {pair: i for i, pair in enumerate(tokenizer.merges.keys())}

        # Montar o pacote final que a GUI espera
        # A GUI espera: {'tokenizer': obj, 'vocab_size': int, 'params': dict}
        final_payload = {
            'tokenizer': tokenizer,
            'vocab_size': len(vocab_list),
            'params': checkpoint.get('params', {}) # Tenta preservar params se existirem
        }

        # Salvar
        output_path = ckpt_path.rsplit('.', 1)[0] + "_vocab.pt"
        torch.save(final_payload, output_path)
        
        print(f"🎉 SUCESSO! Arquivo de vocabulário salvo em: {output_path}")
        print("👉 Agora a GUI vai reconhecer as chaves 'tokenizer', 'vocab_size' e 'params'.")

    except Exception as e:
        print(f"❌ Erro crítico ao extrair: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    if len(sys.argv) > 1:
        extract_vocab(sys.argv[1])
    else:
        print("Uso: python extract_vocab.py <arquivo_checkpoint.ckpt>")
