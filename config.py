import os

# API SETTINGS
OPENAI_API_KEY = ""  # <--- PASTE YOUR OPENAI KEY HERE
MODEL_NAME = "gpt-4o"      # Best for planning
# SIMULATOR SETTINGS (Kept to prevent ImportErrors)
SCENE_NAME = "FloorPlan1" 
WINDOW_SIZE = (800, 800)
VIDEO_OUTPUT = "output.mp4"

# ROBOT & MAPPING SETTINGS
GRID_SIZE = 0.25
REACH_LIMIT = 1.5