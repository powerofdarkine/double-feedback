import os
import shutil
import cv2
import numpy as np
import subprocess
import math
from scipy.spatial import distance
from ai2thor.controller import Controller

class KarmaSimulator:
    def __init__(self, window_size=(600,600)):
        self.window_size = window_size
        self.controller = None
        self._setup_folders()
        self.img_counter = 0
        self.current_scene = None
        self.all_seen_objects = {} 

    def start_scene(self, scene_name):
        if self.controller is None:
            print(f"Initializing Simulator: {scene_name}")
            self.controller = Controller(
                agentMode="default",
                visibilityDistance=100,
                scene=scene_name,
                gridSize=0.25,
                snapToGrid=False,
                rotateStepDegrees=30,
                renderDepthImage=False,
                renderInstanceSegmentation=False,
                width=self.window_size[0],
                height=self.window_size[1],
                fieldOfView=90
            )
        elif self.current_scene != scene_name:
            print(f"Switching Scene to {scene_name}...")
            self.controller.reset(scene=scene_name)
        
        self.current_scene = scene_name
        self.reachable_positions_ = self.controller.step(action="GetReachablePositions").metadata["actionReturn"]
        self.reachable_positions = [(p["x"], p["y"], p["z"]) for p in self.reachable_positions_]
        self.all_seen_objects = {} 

    def _setup_folders(self):
        base = os.path.dirname(__file__)
        self.agent_dir = os.path.join(base, "agent_1")
        if os.path.exists(self.agent_dir): shutil.rmtree(self.agent_dir)
        os.makedirs(self.agent_dir)

    def _save_frame(self, event):
        if event.frame is not None:
            cv2_img = cv2.cvtColor(event.frame, cv2.COLOR_RGB2BGR)
            # Naming matches ai2_thor_controller expectations
            f_name = os.path.join(self.agent_dir, f"Action_{self.img_counter:04d}_0_normal.png")
            cv2.imwrite(f_name, cv2_img)
            self.img_counter += 1

    def LookAround(self):
        print("   [Sim] Looking around to find objects...")
        for _ in range(12): 
            event = self.controller.step(action="RotateRight", degrees=30)
            self._save_frame(event)
            self._update_memory(event.metadata['objects'])

    def _update_memory(self, objects):
        for obj in objects:
            if obj['visible']:
                self.all_seen_objects[obj['objectId']] = obj

    def get_memory_entities(self):
        return self._format_objects(self.all_seen_objects.values())

    def get_scene_entities(self, all_objects=False):
        raw_objects = self.controller.last_event.metadata['objects']
        return self._format_objects(raw_objects)

    def _format_objects(self, raw_objects):
        entities = []
        for obj in raw_objects:
            entities.append({
                'name': obj['objectId'],
                'type': obj['objectType'],
                'position': [obj['position']['x'], obj['position']['y'], obj['position']['z']],
                'attributes': {
                    'isPicked': 1.0 if obj.get('isPickedUp') else 0.0,
                    'isSliced': 1.0 if obj.get('isSliced') else 0.0,
                    'isCooked': 1.0 if obj.get('isCooked') else 0.0,
                    'isToggled': 1.0 if obj.get('isToggled') else 0.0,
                    'isOpen': 1.0 if obj.get('isOpen') else 0.0,
                    'isDirty': 1.0 if obj.get('isDirty') else 0.0,
                    'isFilled': 1.0 if obj.get('isFilledWithLiquid') else 0.0
                },
                'parents': obj.get('parentReceptacles') or []
            })
        return entities

    def get_formatted_object_list(self):
        lines = []
        for obj_id, obj in self.all_seen_objects.items():
            pos = obj['position']
            line = f"- {obj_id} :: {obj['objectType']} @ ({pos['x']:.2f}, {pos['y']:.2f}, {pos['z']:.2f})"
            lines.append(line)
        return "\n".join(lines)

    def _closest_node(self, node, nodes):
        nodes_arr = np.array(nodes)
        dists = distance.cdist([node], nodes_arr)[0]
        closest_idx = np.argmin(dists)
        return nodes_arr[closest_idx]

    def _simulate_walking(self, start_pos, end_pos):
        event = self.controller.step(action="GetShortestPath", position=dict(x=end_pos[0], y=end_pos[1], z=end_pos[2]))
        if event.metadata['lastActionSuccess']:
            corners = event.metadata['actionReturn']['corners']
            for i in range(len(corners) - 1):
                p1, p2 = corners[i], corners[i+1]
                dist = math.sqrt((p2['x']-p1['x'])**2 + (p2['z']-p1['z'])**2)
                steps = max(1, int(dist / 0.1))
                for s in range(steps + 1):
                    t = s / steps
                    nx = p1['x'] + (p2['x'] - p1['x']) * t
                    nz = p1['z'] + (p2['z'] - p1['z']) * t
                    self.controller.step(action="Teleport", position=dict(x=nx, y=p1['y'], z=nz), forceAction=True)
                    self._save_frame(self.controller.last_event)
        else:
            self.controller.step(action="Teleport", position=dict(x=end_pos[0], y=end_pos[1], z=end_pos[2]))
            self._save_frame(self.controller.last_event)

    def GoToObject(self, target_id):
        if target_id not in self.all_seen_objects:
            print(f"Cannot go to {target_id} (Never seen).")
            return False
        target_obj = self.all_seen_objects[target_id]
        obj_center = target_obj["axisAlignedBoundingBox"]["center"]
        dest_pos = [obj_center['x'], obj_center['y'], obj_center['z']]
        crp = self._closest_node(dest_pos, self.reachable_positions)
        agent_pos = self.controller.last_event.metadata['agent']['position']
        self._simulate_walking(agent_pos, crp)
        return True

    # --- NEW & UPDATED ACTIONS ---

    def Interact(self, action_name, target_id):
        """Generic interaction fallback."""
        print(f"Executing {action_name} -> {target_id}")
        event = self.controller.step(action=action_name, objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    def SliceObject(self, target_id):
        print(f"Executing SliceObject -> {target_id}")
        # Note: In AI2-THOR, you often need to hold a Knife first. 
        # using forceAction=True to attempt bypass or ensure success if conditions met.
        event = self.controller.step(action="SliceObject", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    def BreakObject(self, target_id):
        print(f"Executing BreakObject -> {target_id}")
        event = self.controller.step(action="BreakObject", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    def CleanObject(self, target_id):
        print(f"Executing CleanObject -> {target_id}")
        # Requires water/sink usually.
        event = self.controller.step(action="CleanObject", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']
    
    def ThrowObject(self, target_id):
        print(f"Executing ThrowObject -> {target_id}")
        # Throws whatever is in hand. target_id here might be direction or ignored.
        # AI2-THOR Throw uses moveMagnitude
        event = self.controller.step(action="ThrowObject", moveMagnitude=100.0, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    # def OpenObject(self, target_id):
    #     print(f"Executing OpenObject -> {target_id}")
    #     event = self.controller.step(action="OpenObject", objectId=target_id, forceAction=True)
    #     self._save_frame(event)
    #     return event.metadata['lastActionSuccess']

    # def CloseObject(self, target_id):
    #     print(f"Executing CloseObject -> {target_id}")
    #     event = self.controller.step(action="CloseObject", objectId=target_id, forceAction=True)
    #     self._save_frame(event)
    #     return event.metadata['lastActionSuccess']
    
    def OpenObject(self, target_id):
        # FIX: Check if the target is a Faucet or Light, and switch to Toggle
        if "Faucet" in target_id or "Light" in target_id or "Lamp" in target_id:
            print(f"   [Sim] Redirecting OpenObject -> ToggleObjectOn for {target_id}")
            return self.SwitchOn(target_id)

        print(f"Executing OpenObject -> {target_id}")
        event = self.controller.step(action="OpenObject", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    def CloseObject(self, target_id):
        # FIX: Check if the target is a Faucet or Light, and switch to Toggle
        if "Faucet" in target_id or "Light" in target_id or "Lamp" in target_id:
            print(f"   [Sim] Redirecting CloseObject -> ToggleObjectOff for {target_id}")
            return self.SwitchOff(target_id)

        print(f"Executing CloseObject -> {target_id}")
        event = self.controller.step(action="CloseObject", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']
    
    def SwitchOn(self, target_id):
        print(f"Executing SwitchOn -> {target_id}")
        # Mapping SwitchOn to ToggleObjectOn for standard AI2-THOR objects
        event = self.controller.step(action="ToggleObjectOn", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    def SwitchOff(self, target_id):
        print(f"Executing SwitchOff -> {target_id}")
        event = self.controller.step(action="ToggleObjectOff", objectId=target_id, forceAction=True)
        self._save_frame(event)
        return event.metadata['lastActionSuccess']

    def PutObject(self, receptacle_id):
        print(f"Executing PutObject -> {receptacle_id}")
        event = self.controller.step(action="PutObject", objectId=receptacle_id, forceAction=True)
        if not event.metadata['lastActionSuccess']:
             # Fallback logic if physics fails
             objs = self.controller.last_event.metadata['objects']
             held = next((o for o in objs if o['isPickedUp']), None)
             recp = next((o for o in objs if o['objectId'] == receptacle_id), None)
             if held and recp:
                 print("   [Sim] Physics Put failed, forcing placement.")
                 self.controller.step(action="PlaceObjectAtPoint", objectId=held['objectId'], position=recp['position'])
        self._save_frame(self.controller.last_event)
        return True

    def generate_video(self, output_path):
        vid_folder = self.agent_dir
        # Ensure your ffmpeg command matches the file naming in _save_frame
        cmd = ['ffmpeg', '-y', '-framerate', '30', '-i', f'{vid_folder}/Action_%04d_0_normal.png', '-pix_fmt', 'yuv420p', output_path]
        subprocess.call(cmd)

# import os
# import shutil
# import cv2
# import numpy as np
# import subprocess
# import math
# from scipy.spatial import distance
# from ai2thor.controller import Controller

# class KarmaSimulator:
#     def __init__(self, window_size=(600,600)):
#         self.window_size = window_size
#         self.controller = None
#         self._setup_folders()
#         self.img_counter = 0
#         self.current_scene = None
#         self.all_seen_objects = {} 

#     def start_scene(self, scene_name):
#         if self.controller is None:
#             print(f"Initializing Simulator: {scene_name}")
#             self.controller = Controller(
#                 agentMode="default",
#                 visibilityDistance=100,
#                 scene=scene_name,
#                 gridSize=0.25,
#                 snapToGrid=False,
#                 rotateStepDegrees=30,
#                 renderDepthImage=False,
#                 renderInstanceSegmentation=False,
#                 width=self.window_size[0],
#                 height=self.window_size[1],
#                 fieldOfView=90
#             )
#         elif self.current_scene != scene_name:
#             print(f"Switching Scene to {scene_name}...")
#             self.controller.reset(scene=scene_name)
        
#         self.current_scene = scene_name
#         self.reachable_positions_ = self.controller.step(action="GetReachablePositions").metadata["actionReturn"]
#         self.reachable_positions = [(p["x"], p["y"], p["z"]) for p in self.reachable_positions_]
#         self.all_seen_objects = {} 

#     def _setup_folders(self):
#         base = os.path.dirname(__file__)
#         self.agent_dir = os.path.join(base, "agent_1")
#         if os.path.exists(self.agent_dir): shutil.rmtree(self.agent_dir)
#         os.makedirs(self.agent_dir)

#     def _save_frame(self, event):
#         if event.frame is not None:
#             cv2_img = cv2.cvtColor(event.frame, cv2.COLOR_RGB2BGR)
#             f_name = os.path.join(self.agent_dir, f"Action_{self.img_counter:04d}_0_normal.png")
#             cv2.imwrite(f_name, cv2_img)
#             self.img_counter += 1

#     def LookAround(self):
#         print("   [Sim] Looking around to find objects...")
#         for _ in range(12): 
#             event = self.controller.step(action="RotateRight", degrees=30)
#             self._save_frame(event)
#             self._update_memory(event.metadata['objects'])

#     def _update_memory(self, objects):
#         for obj in objects:
#             if obj['visible']:
#                 self.all_seen_objects[obj['objectId']] = obj

#     def get_memory_entities(self):
#         """Converts raw simulator memory into Knowledge Graph format."""
#         return self._format_objects(self.all_seen_objects.values())

#     def get_scene_entities(self, all_objects=False):
#         """Returns CURRENT entities formatted for Verification."""
#         # Get raw objects from the simulator
#         raw_objects = self.controller.last_event.metadata['objects']
#         return self._format_objects(raw_objects)

#     def _format_objects(self, raw_objects):
#         """Helper to format objects into the structure representation.py expects."""
#         entities = []
#         for obj in raw_objects:
#             entities.append({
#                 'name': obj['objectId'], # Maps 'objectId' to 'name'
#                 'type': obj['objectType'],
#                 'position': [obj['position']['x'], obj['position']['y'], obj['position']['z']],
#                 'attributes': {
#                     'isPicked': 1.0 if obj.get('isPickedUp') else 0.0,
#                     'isSliced': 1.0 if obj.get('isSliced') else 0.0,
#                     'isCooked': 1.0 if obj.get('isCooked') else 0.0,
#                     'isToggled': 1.0 if obj.get('isToggled') else 0.0,
#                     'isOpen': 1.0 if obj.get('isOpen') else 0.0,
#                     'isDirty': 1.0 if obj.get('isDirty') else 0.0,
#                     'isFilled': 1.0 if obj.get('isFilledWithLiquid') else 0.0
#                 },
#                 'parents': obj.get('parentReceptacles') or []
#             })
#         return entities

#     def get_formatted_object_list(self):
#         lines = []
#         for obj_id, obj in self.all_seen_objects.items():
#             pos = obj['position']
#             line = f"- {obj_id} :: {obj['objectType']} @ ({pos['x']:.2f}, {pos['y']:.2f}, {pos['z']:.2f})"
#             lines.append(line)
#         return "\n".join(lines)

#     def _closest_node(self, node, nodes):
#         nodes_arr = np.array(nodes)
#         dists = distance.cdist([node], nodes_arr)[0]
#         closest_idx = np.argmin(dists)
#         return nodes_arr[closest_idx]

#     def _simulate_walking(self, start_pos, end_pos):
#         event = self.controller.step(action="GetShortestPath", position=dict(x=end_pos[0], y=end_pos[1], z=end_pos[2]))
#         if event.metadata['lastActionSuccess']:
#             corners = event.metadata['actionReturn']['corners']
#             for i in range(len(corners) - 1):
#                 p1, p2 = corners[i], corners[i+1]
#                 dist = math.sqrt((p2['x']-p1['x'])**2 + (p2['z']-p1['z'])**2)
#                 steps = max(1, int(dist / 0.1))
#                 for s in range(steps + 1):
#                     t = s / steps
#                     nx = p1['x'] + (p2['x'] - p1['x']) * t
#                     nz = p1['z'] + (p2['z'] - p1['z']) * t
#                     self.controller.step(action="Teleport", position=dict(x=nx, y=p1['y'], z=nz), forceAction=True)
#                     self._save_frame(self.controller.last_event)
#         else:
#             self.controller.step(action="Teleport", position=dict(x=end_pos[0], y=end_pos[1], z=end_pos[2]))
#             self._save_frame(self.controller.last_event)

#     def GoToObject(self, target_id):
#         if target_id not in self.all_seen_objects:
#             print(f"Cannot go to {target_id} (Never seen).")
#             return False
#         target_obj = self.all_seen_objects[target_id]
#         obj_center = target_obj["axisAlignedBoundingBox"]["center"]
#         dest_pos = [obj_center['x'], obj_center['y'], obj_center['z']]
#         crp = self._closest_node(dest_pos, self.reachable_positions)
#         agent_pos = self.controller.last_event.metadata['agent']['position']
#         self._simulate_walking(agent_pos, crp)
#         return True

#     def Interact(self, action_name, target_id):
#         # Action Mapping
#         mapped_action = action_name
#         if "Faucet" in target_id or "Lamp" in target_id or "Light" in target_id:
#             if action_name in ["OpenObject", "SwitchOn"]: mapped_action = "ToggleObjectOn"
#             elif action_name in ["CloseObject", "SwitchOff"]: mapped_action = "ToggleObjectOff"
            
#         print(f"Executing {mapped_action} (orig: {action_name}) -> {target_id}")
#         event = self.controller.step(action=mapped_action, objectId=target_id, forceAction=True)
#         self._save_frame(event)
#         return event.metadata['lastActionSuccess']

#     def PutObject(self, receptacle_id):
#         print(f"Executing PutObject -> {receptacle_id}")
#         event = self.controller.step(action="PutObject", objectId=receptacle_id, forceAction=True)
#         if not event.metadata['lastActionSuccess']:
#              objs = self.controller.last_event.metadata['objects']
#              held = next((o for o in objs if o['isPickedUp']), None)
#              recp = next((o for o in objs if o['objectId'] == receptacle_id), None)
#              if held and recp:
#                  self.controller.step(action="PlaceObjectAtPoint", objectId=held['objectId'], position=recp['position'])
#         self._save_frame(self.controller.last_event)
#         return True

#     def generate_video(self, output_path):
#         vid_folder = self.agent_dir
#         cmd = ['ffmpeg', '-y', '-framerate', '30', '-i', f'{vid_folder}/Action_%04d_0_normal.png', '-pix_fmt', 'yuv420p', output_path]
#         subprocess.call(cmd)