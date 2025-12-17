import json
import os
import re

class TaskLoader:
    def __init__(self, task_files):
        self.task_files = task_files

    def get_tasks(self):
        tasks = []
        for f_path in self.task_files:
            if os.path.exists(f_path):
                with open(f_path, 'r') as f:
                    data = json.load(f)
                    # Support both "SimpleTasks" and "tasks" keys
                    tasks.extend(data.get("SimpleTasks", data.get("tasks", [])))
        return tasks

    def parse_goal_condition(self, goal_str):
        """
        Parses strings like: "ON(apple, table): 1, STATE(tomato, clean): 1"
        Returns a list of dictionaries with 'name', 'attributes', and 'relations'.
        """
        goals = []
        if not goal_str: return goals

        # Split by comma
        parts = goal_str.split(',')
        
        for part in parts:
            part = part.strip()
            if not part: continue
            
            # Regex matches: PREDICATE(arg1, arg2): value
            match = re.match(r"([A-Z]+)\(([^)]+)\):\s*(\d+)", part)
            if match:
                predicate = match.group(1)
                args = [a.strip() for a in match.group(2).split(',')]
                
                # Base Object (e.g. apple)
                target_obj = args[0]
                entry = {'name': target_obj, 'attributes': {}, 'relations': {}}
                
                # Logic Mapping
                if predicate == "ON":
                    entry['relations']['parent'] = args[1] # e.g. table
                elif predicate == "INSIDE":
                    entry['relations']['parent'] = args[1] # e.g. sink
                elif predicate in ["TOGGLEON", "SWITCHON"]:
                    entry['attributes']['isToggled'] = 1
                elif predicate in ["TOGGLEOFF", "SWITCHOFF"]:
                    entry['attributes']['isToggled'] = 0
                elif predicate == "STATE":
                    # Handle states like clean, sliced, cooked
                    state = args[1] if len(args) > 1 else ""
                    if state == "clean": entry['attributes']['isDirty'] = 0
                    elif state == "dirty": entry['attributes']['isDirty'] = 1
                    elif state == "sliced": entry['attributes']['isSliced'] = 1
                    elif state == "cooked": entry['attributes']['isCooked'] = 1
                    elif state == "filled": entry['attributes']['isFilled'] = 1
                
                goals.append(entry)
        
        return goals