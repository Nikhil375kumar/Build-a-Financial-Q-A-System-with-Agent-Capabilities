import os
import json

# Function to load JSON files from the given directory
def load_json_files(directory_path):
    json_data = []
    # List all files in the directory
    for filename in os.listdir(directory_path):
        # Check if the file is a JSON file
        if filename.endswith('.json'):
            file_path = os.path.join(directory_path, filename)
            with open(file_path, 'r', encoding='utf-8') as file:
                data = json.load(file)
                json_data.append(data)
                print(f"🔍 Loaded data from {filename}")
    return json_data

# Function to print out the extracted data for preview
def preview_data(json_data):
    for data in json_data:
        print(f"\nCompany: {data['company']}, Year: {data['year']}")
        print(f"Number of chunks: {len(data['chunks'])}")
        for chunk in data['chunks'][:5]:  # Preview the first 5 chunks
            print(f"- {chunk['text'][:200]}...")  # Show first 200 characters

# Function to process the data (example)
def process_json_data(directory_path):
    json_data = load_json_files(directory_path)
    
    # Preview the first few chunks of data
    preview_data(json_data)

    # You can now implement any additional logic, such as chunking, analysis, or embeddings here.

# Example usage
directory_path = r"C:\Users\nikhil kumar\OneDrive\Desktop\Uniqus\dataset"
process_json_data(directory_path)
