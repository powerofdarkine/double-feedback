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
    """
    Returns:
        tuple: (bool success, str error_message)
    """
    for i, triplet in enumerate(triplets):
        head, skill, tail_name = triplet
        print(f"   -> Step {i+1}: {skill} ({tail_name})")

        # 1. Feasibility Check
        exists, msg = kg.query_feasibility(head, skill, tail_name)
        if not exists:
            return False, f"Feasibility Error at step {i+1} [{skill} -> {tail_name}]: {msg}"

        # 2. Get Precise ID
        _, tail_id = kg.get_entity_position(tail_name)
        target_id = tail_id if tail_id else tail_name

        # 3. Execution
        success = False
        if skill == "GoToObject": success = sim.GoToObject(target_id)
        elif skill == "PickupObject": success = sim.Interact("PickupObject", target_id)
        elif skill == "PutObject": success = sim.PutObject(target_id)
        elif skill == "SliceObject": success = sim.SliceObject(target_id)
        elif skill == "BreakObject": success = sim.BreakObject(target_id)
        elif skill == "CleanObject": success = sim.CleanObject(target_id)
        elif skill == "OpenObject": success = sim.OpenObject(target_id)
        elif skill == "CloseObject": success = sim.CloseObject(target_id)
        elif skill == "SwitchOn": success = sim.SwitchOn(target_id)
        elif skill == "SwitchOff": success = sim.SwitchOff(target_id)
        elif skill == "ThrowObject": success = sim.ThrowObject(target_id)
        else: success = sim.Interact(skill, target_id)
        
        if not success:
            return False, f"Execution Error at step {i+1} [{skill} -> {target_id}]: Simulator action failed."
        
        time.sleep(0.1)
        
    return True, "Plan Executed Successfully"



def main():
    print("Loading Tasks...")
    loader = TaskLoader(['Tasks.json']) 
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
        parsed_goals = loader.parse_goal_condition(goal_str)
        
        floor_id = task.get('FloorPlan', 1)
        scene_name = f"FloorPlan{floor_id}"
        sim.start_scene(scene_name)
        
        print(f"\n\n=== TASK {task_id}: {instruction} ===")
        
        sim.LookAround()
        kg.update_task_kg(sim.get_memory_entities())

        # Generate Initial Prompt
        object_list_str = sim.get_formatted_object_list()
        base_prompt = planner.generate_prompt(instruction, scene_name, object_list_str)
        
        current_prompt = base_prompt
        max_retries = 3
        task_success = False

        # --- RETRY LOOP (Now handles both Execution AND Verification failures) ---
        for attempt in range(max_retries):
            print(f"\n   [Planner] Attempt {attempt + 1}/{max_retries}...")
            
            plan_text = planner.call_llm(current_prompt)
            print(f"   [Plan] {plan_text}")
            
            triplets = planner.parse_plan(plan_text)
            
            if not triplets:
                print("   [Error] Empty plan.")
                current_prompt += "\n\nError: The plan was empty. Please provide valid steps."
                continue

            # 1. Execute Plan
            exec_success, error_msg = execute_task_steps(triplets, sim, kg)

            if not exec_success:
                # EXECUTION FAILED -> Retry
                print(f"   [Retry Triggered - Execution Fail] {error_msg}")
                current_prompt += f"\n\nExecution Failed: {error_msg}. Please regenerate a corrected plan."
                continue 

            # 2. Verify Goal (Only if execution succeeded)
            current_entities = sim.get_scene_entities(all_objects=True)
            verify_success, feedback = dr.verify_scene_effect(current_entities, parsed_goals)

            if verify_success:
                # SUCCESS -> Exit loop
                print(f"✅ TASK {task_id} SUCCESS!")
                task_success = True
                break
            else:
                # VERIFICATION FAILED -> Retry
                print(f"   [Retry Triggered - Verification Fail] {feedback}")
                current_prompt += f"\n\nThe plan executed, but the goal was not met. Verification Feedback: {feedback}. Please add missing steps or correct the plan."

        if not task_success:
             print(f"❌ TASK {task_id} FAILED: Maximum retries reached.")

        sim.generate_video(f"videos/task_{task_id}.mp4")

if __name__ == "__main__":
    main()