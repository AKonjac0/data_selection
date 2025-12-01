import ast
from utils.utils import *


if __name__ == "__main__":
    np.random.seed(0)

    import argparse

    parser = argparse.ArgumentParser(description='Run Greedy Aopt on Alpaca dataset')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--model', type=str, default='model/qwen2.5-0.5B-Instruct', help='HuggingFace model name')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    parser.add_argument('--device', type=str, default=None, help='Device (cuda or cpu)')
    parser.add_argument('--cached_embeddings', type=str, default=None, help='Optional path to cached token file (.pt)')
    parser.add_argument('--save_embeddings', type=str, default=None, help='Optional path to save token file (.pt)')
    parser.add_argument('--no_alpaca', action='store_true', help='Use this flag for Wikipedia parquet files instead of Alpaca JSON files')
    
    
    args = parser.parse_args()

    model, tokenizer = load_model(args.model, args.device, dtype=torch.float32)
    data, embeddings = load_data_and_embeddings(
        model, tokenizer, 
        args.input, model_name=args.model, device=args.device,
        cached_embeddings=args.cached_embeddings, save_embeddings_path=args.save_embeddings,
        no_alpaca=args.no_alpaca, dtype=torch.float32
    )
    
    with open("index.txt", "r") as f:
        indices = f.read().strip()
    lst = ast.literal_eval(indices)   # 安全转换
    print(type(lst))
    selected_new = lst
    print("selected indices:", selected_new)
    
    get_sample_json(data_list=data, output_file_path = args.output, indices=selected_new)




# python process_index.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_AoptLocal_1k_nocap.json --cached_embeddings saves/embeddings_alpaca.pt --model model/qwen2.5-0.5B-Instruct --num_select 1000 --device cuda