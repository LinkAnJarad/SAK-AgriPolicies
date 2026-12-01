import streamlit as st
from langchain_core.messages import BaseMessage, AIMessage, HumanMessage
import networkx as nx

import requests
from dotenv import load_dotenv
import os
from uuid import uuid4


pages = st.navigation([
    st.Page(
            "chat_page.py",
            title="Chat",
    ),
    st.Page(
            "kg_page.py",
            title="Knowledge Graph",
    ),
])

pages.run()
