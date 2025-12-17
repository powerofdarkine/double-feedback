from openai import OpenAI
import os
from config import OPENAI_API_KEY, MODEL_NAME

class DoubleFeedbackPlanner:
    def __init__(self):
        self.client = OpenAI(api_key=OPENAI_API_KEY)
        if not os.path.exists("prompts"): os.makedirs("prompts")

#     def generate_prompt(self, task_description, scene_name, object_list_str):
#         prompt = f"""
# [Task Knowledge Background]
# You are a robotic planner in the AI2-THOR simulator.
# Scene: {scene_name}
# Skills: [GoToObject, PickupObject, SliceObject, PutObject, OpenObject, CloseObject, SwitchOn, SwitchOff, ThrowObject]

# [Visible Entities]
# {object_list_str}

# [Task]
# {task_description}

# [Instructions]
# 1. Generate a plan strictly as triplets: (Robot, Skill, Object) > ...
# 2. Use ONLY the objects listed above.
# 3. If an object (like Apple) is not in the list, look for a container (Fridge, Cabinet) to open first.
# 4. Output ONLY the plan string.
# """
#         with open("prompts/openai_prompt_log.txt", "w", encoding="utf-8") as f:
#             f.write(prompt)
#         return prompt

    def generate_prompt(self, task_description, scene_name, object_list_str):
        prompt = f"""
[Task Knowledge Background]
You are a robotic planner in the AI2-THOR simulator.
Scene: {scene_name}
Skills: [GoToObject, PickupObject, SliceObject, PutObject, OpenObject, CloseObject, SwitchOn, SwitchOff, ThrowObject]

[Visible Entities]
{object_list_str}

[Task]
{task_description}

[Instructions]
1. Generate a plan strictly as triplets: (Robot, Skill, Object) > ...
2. Use ONLY the objects listed above.
3. If an object (like Apple) is not in the list, look for a container (Fridge, Cabinet) to open first.
4. IMPORTANT: Do NOT turn off devices (SwitchOff/CloseObject) unless the task explicitly asks to "stop" or "turn off".
5. Output ONLY the plan string.
"""
        with open("prompts/openai_prompt_log.txt", "w", encoding="utf-8") as f:
            f.write(prompt)
        return prompt

    def call_llm(self, prompt):
        try:
            response = self.client.chat.completions.create(
                model=MODEL_NAME,
                messages=[
                    {"role": "system", "content": "You are a precise robot task planner."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.0
            )
            return response.choices[0].message.content.strip()
        except Exception as e:
            print(f"   [OpenAI] Error: {e}")
            return ""

    def parse_plan(self, text):
        steps = []
        if not text: return steps
        raw_steps = text.split(">")
        for s in raw_steps:
            parts = s.strip().replace("(", "").replace(")", "").split(",")
            if len(parts) >= 3:
                steps.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
        return steps

# from openai import OpenAI
# import os
# import time
# from config import OPENAI_API_KEY, MODEL_NAME, API_BASE_URL

# class DoubleFeedbackPlanner:
#     def __init__(self):
#         # CRITICAL: We pass 'base_url' to route requests to OpenRouter
#         self.client = OpenAI(
#             api_key=OPENAI_API_KEY,
#             base_url=API_BASE_URL
#         )
#         if not os.path.exists("prompts"): os.makedirs("prompts")

#     def generate_prompt(self, task_description, scene_name, object_list_str):
#         prompt = f"""
# [Task Context]
# Simulator: AI2-THOR
# Scene: {scene_name}
# Robot Skills: [GoToObject, PickupObject, SliceObject, PutObject, OpenObject, CloseObject, SwitchOn, SwitchOff, ThrowObject, BreakObject]

# [Visible Objects]
# The robot has spun around and seen these objects:
# {object_list_str}

# [Goal]
# Task: {task_description}

# [Instructions]
# 1. Generate a plan as a sequence of triplets: (Robot, Skill, Object).
# 2. Use ONLY the objects listed above.
# 3. If an object is not listed (like "Apple" inside a fridge), you must plan to Open the container (Fridge) first.
# 4. Output strictly the plan string joined by '>'.

# [Example]
# Task: Slice Apple
# Output: (Robot, GoToObject, Knife) > (Robot, PickupObject, Knife) > (Robot, GoToObject, Apple) > (Robot, SliceObject, Apple)
# """
#         with open("prompts/openrouter_prompt_log.txt", "w", encoding="utf-8") as f:
#             f.write(prompt)
#         return prompt

#     def call_llm(self, prompt):
#         try:
#             # We add extra headers for OpenRouter (optional but good practice)
#             response = self.client.chat.completions.create(
#                 model=MODEL_NAME,
#                 messages=[
#                     {"role": "system", "content": "You are a robot task planner. Output only the plan string."},
#                     {"role": "user", "content": prompt}
#                 ],
#                 extra_headers={
#                     "HTTP-Referer": "http://localhost:3000",
#                     "X-Title": "KarmaRobot"
#                 },
#                 temperature=0.0
#             )
#             return response.choices[0].message.content.strip()
#         except Exception as e:
#             print(f"   [OpenRouter] Error: {e}")
#             return ""

#     def parse_plan(self, text):
#         steps = []
#         if not text: return steps
#         raw_steps = text.split(">")
#         for s in raw_steps:
#             parts = s.strip().replace("(", "").replace(")", "").split(",")
#             if len(parts) >= 3:
#                 steps.append((parts[0].strip(), parts[1].strip(), parts[2].strip()))
#         return steps