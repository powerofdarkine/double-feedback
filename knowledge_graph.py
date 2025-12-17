import networkx as nx
import json
import os

class KnowledgeGraph:
    def __init__(self):
        self.task_kg = nx.DiGraph()
        self.robot_kg = nx.DiGraph()
        self.experience_memory = [] # New: Stores successful plans
        self._initialize_robot_kg()
        self._load_memory() # Load past experiences if file exists

    def _initialize_robot_kg(self):
        self.robot_kg.add_node("Robot", type="Agent")
        skills = [
            "GoToObject", "OpenObject", "CloseObject", "BreakObject", 
            "SliceObject", "SwitchOn", "SwitchOff", "PickupObject", 
            "PutObject", "DropHandObject", "ThrowObject"
        ]
        for skill in skills:
            self.robot_kg.add_node(skill, type="Skill")
            self.robot_kg.add_edge("Robot", skill, relation="HasSkill")

    def update_task_kg(self, entities):
        """Rebuilds Task KG from perception data."""
        self.task_kg.clear()
        for obj in entities:
            obj_id = obj['name']
            self.task_kg.add_node(obj_id, type="Entity", position=obj['position'])
            for attr, value in obj['attributes'].items():
                attr_node = f"{attr}_{value}"
                self.task_kg.add_node(attr_node, type="Attribute")
                self.task_kg.add_edge(obj_id, attr_node, relation="HasAttribute")

    def query_feasibility(self, head, skill, tail):
        # 1. Check Skill
        if head == "Robot" and not self.robot_kg.has_edge("Robot", skill):
            return False, f"Robot missing skill: {skill}"
        
        # 2. Check Entity Existence (Fuzzy Match)
        target_found = False
        for node in self.task_kg.nodes:
            if tail.lower() in node.lower():
                target_found = True
                break
        if not target_found:
            return False, f"Object {tail} not found in scene."
            
        return True, "OK"

    def get_entity_position(self, partial_name):
        for node, data in self.task_kg.nodes(data=True):
            if partial_name.lower() in node.lower() and 'position' in data:
                return data['position'], node
        return None, None

    # --- NEW: MEMORY FUNCTIONALITY ---
    def add_experience(self, task_desc, plan):
        """Saves a successful (Task, Plan) pair to memory."""
        experience = {"task": task_desc, "plan": plan}
        self.experience_memory.append(experience)
        # Save to file (Simulating persistent KG updates)
        with open("kg_experience_memory.json", "w") as f:
            json.dump(self.experience_memory, f, indent=2)
        print(f"[KG] New experience added: {task_desc}")

    def _load_memory(self):
        if os.path.exists("kg_experience_memory.json"):
            with open("kg_experience_memory.json", "r") as f:
                self.experience_memory = json.load(f)

    def retrieve_similar_experience(self, current_task):
        """Simple retrieval of past plans (Keyword match)"""
        for exp in self.experience_memory:
            # Simple keyword overlap check
            if any(word in current_task.lower() for word in exp['task'].lower().split()):
                return exp['plan']
        return None