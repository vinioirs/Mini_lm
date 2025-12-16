import torch
import os
import sys
import argparse

def format_size(size):
    for unit in ['B', 'KB', 'MB', 'GB']:
        if size < 1024:
            return f"{size:.2f} {unit}"
        size /= 1024
    return f"{size:.2f} TB"

def extract_model(input_path, output_path=None):
    if not os.path.exists(input_path):
        print(f"❌ Erro: Arquivo não encontrado: {input_path}")
        return

    print(f"📂 Carregando checkpoint: {input_path} ...")
    try:
        # Carrega em CPU para garantir que rode em qualquer máquina
        checkpoint = torch.load(input_path, map_location='cpu')
    except Exception as e:
        print(f"❌ Erro ao carregar arquivo: {e}")
        return

    # Verifica se é um checkpoint válido do MiniLLM
    if not isinstance(checkpoint, dict) or 'model_state_dict' not in checkpoint:
        print("⚠️ Aviso: O arquivo não parece ser um checkpoint padrão (dicionário com model_state_dict).")
        print("   Tentando salvar como está, mas pode não funcionar se for apenas o state_dict puro.")
        clean_dict = checkpoint
    else:
        # Cria o dicionário limpo apenas com o essencial para inferência
        clean_dict = {
            'model_state_dict': checkpoint['model_state_dict'],
            'params': checkpoint.get('params', {}),  # Crucial para a GUI saber a arquitetura
            'mode': checkpoint.get('mode', 'fast'),
            'date': checkpoint.get('date', ''),
            'vocab': checkpoint.get('vocab', None)   # Caso o vocab esteja embutido (Char-level as vezes)
        }
        
        # Se tiver config do tokenizador separado, preserva
        if 'tokenizer_config' in checkpoint:
            clean_dict['tokenizer_config'] = checkpoint['tokenizer_config']

    # Define nome de saída se não informado
    if output_path is None:
        base, ext = os.path.splitext(input_path)
        output_path = f"{base}_clean.pt"

    print(f"💾 Salvando modelo limpo em: {output_path} ...")
    torch.save(clean_dict, output_path)

    # Comparativo de tamanho
    original_size = os.path.getsize(input_path)
    new_size = os.path.getsize(output_path)
    reduction = (1 - new_size / original_size) * 100

    print("-" * 40)
    print(f"✅ Sucesso!")
    print(f"📉 Tamanho Original: {format_size(original_size)}")
    print(f"📉 Tamanho Limpo:    {format_size(new_size)}")
    print(f"🚀 Redução:          {reduction:.1f}%")
    print("-" * 40)

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Extrai apenas os pesos do modelo de um checkpoint completo.")
    parser.add_argument("checkpoint", help="Caminho para o arquivo .ckpt ou .pt original")
    parser.add_argument("--output", "-o", help="Caminho de saída (opcional)", default=None)
    
    if len(sys.argv) < 2:
        parser.print_help()
        sys.exit(1)
        
    args = parser.parse_args()
    extract_model(args.checkpoint, args.output)
