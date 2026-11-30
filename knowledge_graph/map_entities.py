from rapidfuzz import fuzz
import json
from tqdm import tqdm

THRESHOLD = 87 # move to config.py

with open('knowledge_graph/entities_raw.json', 'r') as f:
    entities_raw = json.load(f)

with open('knowledge_graph/entity_equivalents.json', 'r') as f:
    entity_equivalents = json.load(f)



# r = fuzz.token_set_ratio("republic act no. 8371", "republic act 8371")

entities_mapped = []
mapped_count = 0

entity_types_to_check = list(entity_equivalents.keys())

for chunk in tqdm(entities_raw):
    
    if len(chunk["entity_list"]) == 0:
        continue

    entity_dict_mapped = dict()

    for entity_type in list(chunk["entity_dict"].keys()):
        if entity_type not in entity_types_to_check:
            entity_dict_mapped[entity_type] = chunk["entity_dict"][entity_type]
            continue

        mapped_entity_list = []

        for raw_entity in chunk["entity_dict"][entity_type]:

            best_mapping = ""
            best_score = 0

            if len(raw_entity) <= 6: # full text matching for acronyms
                if raw_entity in entity_equivalents[entity_type]:
                    best_mapping = entity_equivalents[entity_type][raw_entity]
                    mapped_count += 1
                else:
                    best_mapping = raw_entity
                mapped_entity_list.append(best_mapping)
                continue


            for entity_equivalent in entity_equivalents[entity_type]:
                score = fuzz.ratio(raw_entity, entity_equivalent)
                if score > best_score:
                    best_mapping = entity_equivalents[entity_type][entity_equivalent]
                    best_score = score
            
            if best_score < THRESHOLD:
                best_mapping = raw_entity
            else:
                mapped_count += 1
            mapped_entity_list.append(best_mapping)

        entity_dict_mapped[entity_type] = mapped_entity_list

    
    entities_mapped.append(
        {
            "entity_dict": entity_dict_mapped,
            "source_file": chunk["source_file"],
            "chunk_id": chunk["chunk_id"]
        }
    )


with open("knowledge_graph/entities_mapped.json", "w", encoding="utf-8") as f:
    json.dump(entities_mapped, f, indent=4, ensure_ascii=False)

print(f"Mapped {mapped_count} entities.")
