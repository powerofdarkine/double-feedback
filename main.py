import time
import os
import numpy as np
from config import SCENE_NAME, VIDEO_OUTPUT, REACH_LIMIT
from task_loader import TaskLoader
from knowledge_graph import KnowledgeGraph
from representation import DistributedRepresentation
from karma_sim import KarmaSimulator
from planner import DoubleFeedbackPlanner

def execute_task_steps(triplets, sim, kg):
    for i, triplet in enumerate(triplets):
        head, skill, tail_name = triplet
        print(f"   -> Step {i+1}: {skill} ({tail_name})")

        # 1. Feasibility Check
        exists, msg = kg.query_feasibility(head, skill, tail_name)
        if not exists:
            print(f"      [Feasibility Fail] {msg}")
            return False

        # 2. Get Precise ID from KG
        # The planner gives "Apple", but we need "Apple|-00.47..."
        _, tail_id = kg.get_entity_position(tail_name)
        
        # Fallback: If KG lookup failed, use the name directly
        target_id = tail_id if tail_id else tail_name

        # 3. Execution - Routing to specific Sim methods
        success = False
        
        if skill == "GoToObject": 
            success = sim.GoToObject(target_id)
            
        elif skill == "PickupObject": 
            success = sim.Interact("PickupObject", target_id)
            
        elif skill == "PutObject": 
            success = sim.PutObject(target_id)
            
        # --- NEW ACTIONS ROUTING ---
        elif skill == "SliceObject":
            success = sim.SliceObject(target_id)
            
        elif skill == "BreakObject":
            success = sim.BreakObject(target_id)
            
        elif skill == "CleanObject":
            success = sim.CleanObject(target_id)
            
        elif skill == "OpenObject":
            success = sim.OpenObject(target_id)
            
        elif skill == "CloseObject":
            success = sim.CloseObject(target_id)
            
        elif skill == "SwitchOn":
            success = sim.SwitchOn(target_id)
            
        elif skill == "SwitchOff":
            success = sim.SwitchOff(target_id)
            
        elif skill == "ThrowObject":
            success = sim.ThrowObject(target_id)
            
        else:
            # Fallback for anything else (ToggleObjectOn, etc.)
            success = sim.Interact(skill, target_id)
        
        if not success:
            print(f"      [Execution Fail] Action failed.")
        
        time.sleep(0.1)
    return True

def main():
    print("Loading Simple Tasks...")
    loader = TaskLoader(['simple_tasks.json']) 
    tasks = loader.get_tasks()

    if not os.path.exists("videos"): os.makedirs("videos")

    sim = KarmaSimulator()
    kg = KnowledgeGraph()
    dr = DistributedRepresentation()
    planner = DoubleFeedbackPlanner()

    for task in tasks:
        task_id = task['ID']
        instruction = task['Instruction']
        goal_str = task['Goal Condition']
        
        floor_id = task.get('FloorPlan', 1)
        scene_name = f"FloorPlan{floor_id}"
        sim.start_scene(scene_name)
        
        print(f"\n\n=== TASK {task_id}: {instruction} ===")
        
        sim.LookAround()
        
        # Perception
        kg.update_task_kg(sim.get_memory_entities())

        # Generate Prompt
        object_list_str = sim.get_formatted_object_list()
        prompt = planner.generate_prompt(instruction, scene_name, object_list_str)
        
        print("   [Planner] Asking OpenAI...")
        plan_text = planner.call_llm(prompt)
        print(f"   [Plan] {plan_text}")
        
        triplets = planner.parse_plan(plan_text)
        if triplets:
            execute_task_steps(triplets, sim, kg)

        # Verify
        parsed_goals = loader.parse_goal_condition(goal_str)
        current_entities = sim.get_scene_entities(all_objects=True)
        success, feedback = dr.verify_scene_effect(current_entities, parsed_goals)

        if success:
            print(f"✅ TASK {task_id} SUCCESS!")
        else:
            print(f"❌ TASK {task_id} FAILED: {feedback}")

        sim.generate_video(f"videos/task_{task_id}.mp4")

if __name__ == "__main__":
    main()
    
    
# import time
# import os
# import numpy as np
# from config import SCENE_NAME, VIDEO_OUTPUT, REACH_LIMIT
# from task_loader import TaskLoader
# from knowledge_graph import KnowledgeGraph
# from representation import DistributedRepresentation
# from karma_sim import KarmaSimulator
# from planner import DoubleFeedbackPlanner

# def execute_task_steps(triplets, sim, kg):
#     for i, triplet in enumerate(triplets):
#         head, skill, tail_name = triplet
#         print(f"   -> Step {i+1}: {skill} ({tail_name})")

#         # 1. Feasibility Check
#         exists, msg = kg.query_feasibility(head, skill, tail_name)
#         if not exists:
#             print(f"      [Feasibility Fail] {msg}")
#             return False

#         # 2. Get Precise ID from KG
#         # The planner gives "Apple", but we need "Apple|-00.47..."
#         _, tail_id = kg.get_entity_position(tail_name)
        
#         # Fallback: If KG lookup failed (rare), use the name directly
#         target_id = tail_id if tail_id else tail_name

#         # 3. Execution
#         success = False
#         if skill == "GoToObject": 
#             success = sim.GoToObject(target_id)
#         elif skill == "PickupObject": 
#             success = sim.Interact("PickupObject", target_id)
#         elif skill == "PutObject": 
#             success = sim.PutObject(target_id)
#         elif skill in ["OpenObject", "CloseObject", "SliceObject", "ToggleObjectOn", "ToggleObjectOff", "ThrowObject", "BreakObject"]:
#             success = sim.Interact(skill, target_id)
        
#         if not success:
#             print(f"      [Execution Fail] Action failed.")
        
#         time.sleep(0.1)
#     return True

# def main():
#     print("Loading Simple Tasks...")
#     loader = TaskLoader(['simple_tasks.json']) 
#     tasks = loader.get_tasks()

#     if not os.path.exists("videos"): os.makedirs("videos")

#     sim = KarmaSimulator()
#     kg = KnowledgeGraph()
#     dr = DistributedRepresentation()
#     planner = DoubleFeedbackPlanner()

#     for task in tasks:
#         task_id = task['ID']
#         instruction = task['Instruction']
#         goal_str = task['Goal Condition']
        
#         # 1. Start Scene
#         floor_id = task.get('FloorPlan', 1)
#         scene_name = f"FloorPlan{floor_id}"
#         sim.start_scene(scene_name)
        
#         print(f"\n\n=== TASK {task_id}: {instruction} ===")
        
#         # 2. LOOK AROUND
#         sim.LookAround()
        
#         # 3. Perception (Update KG with FORMATTED memory)
#         # --- FIX IS HERE ---
#         kg.update_task_kg(sim.get_memory_entities())

#         # 4. Generate Prompt
#         object_list_str = sim.get_formatted_object_list()
#         prompt = planner.generate_prompt(instruction, scene_name, object_list_str)
        
#         print("   [Planner] Asking OpenAI...")
#         plan_text = planner.call_llm(prompt)
#         print(f"   [Plan] {plan_text}")
        
#         triplets = planner.parse_plan(plan_text)
#         if triplets:
#             execute_task_steps(triplets, sim, kg)

#         # 5. Verify
#         parsed_goals = loader.parse_goal_condition(goal_str)
#         current_entities = sim.get_scene_entities(all_objects=True)
#         success, feedback = dr.verify_scene_effect(current_entities, parsed_goals)

#         if success:
#             print(f"✅ TASK {task_id} SUCCESS!")
#         else:
#             print(f"❌ TASK {task_id} FAILED: {feedback}")

#         sim.generate_video(f"videos/task_{task_id}.mp4")

# if __name__ == "__main__":
#     main()