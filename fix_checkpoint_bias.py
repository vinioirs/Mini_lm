import torch
import os
import sys

def fix_checkpoint(file_path):
    print(f"🔧 Analisando arquivo: {file_path}")
    
    try:
        # Carregar checkpoint (map_location='cpu' para evitar erro de falta de GPU)
        checkpoint = torch.load(file_path, map_location='cpu')
        
        # Verificar se é um dicionário completo ou apenas state_dict
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            params = checkpoint.get('params', {})
            context_len = params.get('context_len', 256) # Padrão seguro se não encontrar
            print(f"ℹ️ Formato completo detectado. Context Length: {context_len}")
        else:
            # Assume que é apenas o state_dict (formato raw)
            state_dict = checkpoint
            context_len = 256 # Valor padrão, ajuste se necessário
            print("⚠️ Formato raw (state_dict puro) detectado. Assumindo context_len=256.")
            print("   Se o seu modelo usa outro tamanho, edite este script.")

        # Verificar chaves ausentes
        keys_added = 0
        new_state_dict = state_dict.copy()
        
        # Criar matriz de bias padrão
        bias_tensor = torch.tril(torch.ones(context_len, context_len)).view(1, 1, context_len, context_len)
        
        # Identificar prefixos das camadas de atenção
        # Padrão: layers.0.attention...
        layer_prefixes = set()
        for key in state_dict.keys():
            if "attention.wq.weight" in key:
                # Extrai "layers.0.attention" de "layers.0.attention.wq.weight"
                prefix = key.rsplit(".wq.weight", 1)[0]
                layer_prefixes.add(prefix)
        
        for prefix in layer_prefixes:
            bias_key = f"{prefix}.bias"
            if bias_key not in state_dict:
                print(f"   ➕ Adicionando chave faltante: {bias_key}")
                new_state_dict[bias_key] = bias_tensor
                keys_added += 1
        
        if keys_added == 0:
            print("✅ Nenhuma chave 'bias' estava faltando. O arquivo já parece compatível.")
            return

        # Salvar arquivo corrigido
        new_file_path = file_path.replace(".pt", "_fixed.pt").replace(".ckpt", "_fixed.ckpt")
        if new_file_path == file_path:
            new_file_path = file_path + "_fixed.pt"
            
        # Preservar estrutura original
        if isinstance(checkpoint, dict) and 'model_state_dict' in checkpoint:
            checkpoint['model_state_dict'] = new_state_dict
            torch.save(checkpoint, new_file_path)
        else:
            torch.save(new_state_dict, new_file_path)
            
        print(f"🎉 Arquivo corrigido salvo como: {new_file_path}")
        print("👉 Tente carregar ESTE arquivo na interface do MiniLLM.")

    except Exception as e:
        print(f"❌ Erro ao processar arquivo: {e}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
        fix_checkpoint(file_path)
    else:
        print("Uso: python fix_checkpoint_bias.py <caminho_do_modelo.pt>")
        print("Exemplo: python fix_checkpoint_bias.py modelos/minilm_v6_colab_ep10.pt")
