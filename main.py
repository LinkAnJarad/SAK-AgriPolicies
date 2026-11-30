from agent.agent import Agent
import pickle as pkl
from langchain_core.messages import ToolMessage, AIMessage
import json
import requests
from langchain_core.documents import Document
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings
import os
from dotenv import load_dotenv

load_dotenv()

# agent = Agent()

# prompt = """Hello! Are there any PH policies for modernizing fisheries through research?"""
# messages = agent.call_agent(prompt)

# print(messages)

# with open('msg.pkl', 'wb') as f:
#     pkl.dump(messages, f)

# for i in messages:
#     print("--------------")
#     print(i.content)

# with open('msg.pkl', 'rb') as f:
#     messages = pkl.load(f)

from gliner2 import AutoExtractor
from tqdm import tqdm

print("Loading NER extractor...")
ner_extractor = AutoExtractor.from_pretrained(
    "fastino/gliner2.5-multi-v1",
    map_location="cuda",   
    quantize=True
)

ENTITY_SCHEMA = { # move to config.py
    "LegalInstrument": "laws, executive orders, administrative orders, decrees, and joint orders. Capture title, number, date, and issuing body as properties",
    "Provision": "a section or requirement that states a rule, duty, eligibility condition, or deadline. Link it to its source instrument so answers can be traced to a specific passage.",
    "OrganizationOrAuthority": "agencies, persons with authority, and local bodies such as DENR, DAR, DA, BFAR, NCIP, LGUs, and CENROs",
    "PlanOrProgram": "strategies and initiatives such as the National Irrigation Master Plan, National Drought Plan, and CBFM Strategic Plan.",
    "AgreementOrTenureInstrument": "instruments that grant or govern rights to use or manage land, such as SFLMA.",
    "LandOrNaturalResource": "land categories and resources such as forest land, agricultural land, peatland, protected areas, and ancestral domains.",
    "StakeholderGroup": "people affected by or participating in policies, such as farmers, Indigenous Cultural Communities, CBFM organizations, and fisherfolk.",
    "ActivityOrPractice": "actions the policies regulate or promote, such as land conversion, bamboo harvesting, irrigation development, and biodiversity-friendly farming."
}
ENTITY_CONF_THRESHOLD = 0.8  # move to config.py


with open("doc_cache/docs.pkl", 'rb') as doc_cache_file:
	docs = pkl.load(doc_cache_file)

extracted_entities = []

for doc in tqdm(docs[:3]):
	text = doc.page_content
	results = ner_extractor.extract_entities(
		text,
		ENTITY_SCHEMA,
		include_confidence=True,
	)
	results = results["entities"]

	entity_list = []
	entity_dict = dict()

	for entity_type in results:
		for entity in results[entity_type]:

			text = entity["text"].strip().lower()
			if entity["confidence"] >= ENTITY_CONF_THRESHOLD:
				entity_list.append(text)

				if entity_type not in entity_dict:
					entity_dict[entity_type] = []
				entity_dict[entity_type].append(text)

	extracted_entities.append(
		{
			"entity_list": entity_list,
			"entity_dict": entity_dict
		}
	)

	

print(extracted_entities)



