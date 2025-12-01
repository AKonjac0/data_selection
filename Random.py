import json
import random
import time
def load_json_file(file_path):
    with open(file_path, 'r', encoding='utf-8') as file:
        data = json.load(file)
    return data

def save_json_file(data, file_path):
    with open(file_path, 'w', encoding='utf-8') as file:
        json.dump(data, file, ensure_ascii=False, indent=4)

def select_random_objects(data, k):
    if not isinstance(data, list):
        raise ValueError("The JSON data should be a list of objects.")
    if k > len(data):
        raise ValueError(f"The value of k ({k}) cannot be greater than the number of objects in the JSON file ({len(data)}).")
    selected_objects = random.sample(data, k)
    return selected_objects

if __name__ == "__main__":

    import argparse

    parser = argparse.ArgumentParser(description='random select')
    parser.add_argument('--input', type=str, default='data/alpaca/alpaca_data_en_52k.json', help='Path to input JSON dataset')
    parser.add_argument('--output', type=str, default='selected_Aopt.json', help='File to write selected indices')
    parser.add_argument('--num_select', type=int, default=1000, help='Number of sentences to select k')
    
    args = parser.parse_args()
    random.seed(time.time())
    try:
        data = load_json_file(args.input)
        selected_objects = select_random_objects(data, args.num_select)
        save_json_file(selected_objects, args.output)
        print(f"Successfully selected {args.num_select} objects and saved to {args.output}")
    except Exception as e:
        print(f"An error occurred: {e}")

# python Random.py --input data/alpaca/alpaca_data_en_52k.json --output results/alpaca_random_1k_2.json --num_select 1000