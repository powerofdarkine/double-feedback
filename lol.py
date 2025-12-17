import google.generativeai as genai
import os

# ---------------------------------------------------------
# PASTE YOUR KEY INSIDE THE QUOTES BELOW
# ---------------------------------------------------------
genai.configure(api_key="AIzaSyAJiEfIekB_0MAn6saOrToCWYz-9_lEsv0") 

print("Checking available models...")
for m in genai.list_models():
    if 'generateContent' in m.supported_generation_methods:
        print(m.name)