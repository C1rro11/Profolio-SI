from typing import List
import requests
import re
import weaviate
from weaviate.classes.config import Configure, Property, DataType, Tokenization
from weaviate.util import generate_uuid5
import tqdm
from weaviate.classes.query import Filter
from functions import get_chunks_fixed_size, get_chunks_fixed_size_with_overlap, mixed_chunking, get_chunks_by_paragraph
from functions2 import get_book_text_objects, chunk_chapter
# url = "https://raw.githubusercontent.com/progit/progit2/main/book/01-introduction/sections/what-is-git.asc"
# source_text = requests.get(url).text

# fixed_size_chunks = get_chunks_fixed_size(source_text, chunk_size = 250)
# print(len(fixed_size_chunks)) # len # of chunks
# print(fixed_size_chunks[:3]) # check the first 3 chunks

# for chosen_size in [5, 25, 100]:
#     chunks = get_chunks_fixed_size_with_overlap(source_text, chosen_size, overlap_fraction=0.2)
#     # Print outputs to screen
#     print(f"\nSize {chosen_size} - {len(chunks)} chunks returned.")
#     for i in range(3):
#         print(f"Chunk {i+1}(chunked by overlapping with fixed size): {chunks[i]}")

# for marker in ["\n\n", "\n=="]:
#     chunks = source_text.split(marker)
#     for i in range(3):
#         print(f"Chunk {i+1}(chunked by marker): {chunks[i]}")

# mixed_chunks = mixed_chunking(source_text)
# for i in range(3):
#     print(f"Chunk {i+1}(chunked by mixed method): {repr(mixed_chunks[i])}")

text_objs = get_book_text_objects()
print(text_objs[0].keys())

chunk_obj_sets = dict()
for book_text_obj in text_objs:
    text = book_text_obj["body"]  # whole text

    for strategy_name, chunk in [
        ["fixed_size_25", get_chunks_fixed_size_with_overlap(text, 25, 0.2)],  #loop, getting each chunks by methods
        ["fixed_size_100", get_chunks_fixed_size_with_overlap(text, 100, 0.2)],
        ["para_chunks", get_chunks_by_paragraph(text)],
        ["para_chunks_min_25", mixed_chunking(text)]
    ]:
    
        chunk_objs = chunk_chapter(book_text_obj, chunk) # chunk by chapter

        if strategy_name not in chunk_obj_sets.keys():
            chunk_obj_sets[strategy_name] = list() # build chunk strategy name 
        
        chunk_obj_sets[strategy_name] += chunk_objs

# print(chunk_obj_sets.keys())
# chunk_type = 'fixed_size_25' # Change it to check the different chunks!
# print(chunk_obj_sets[chunk_type][0:2])
