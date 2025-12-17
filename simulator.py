import os
import shutil
import cv2
import numpy as np
import subprocess
import re
import math
from scipy.spatial import distance
from ai2thor.controller import Controller

class ThorSimulator:
    def __init__(self, scene_name="FloorPlan28", grid_size=0.25):
        self._cleanup_folders()

        # Initialize Controller
        self.controller = Controller(
            agentMode="default",
            visibilityDistance=100,
            scene=scene_name,
            gridSize=grid_size,
            snapToGrid=False,
            rotateStepDegrees=20,
            renderDepthImage=False,
            renderInstanceSegmentation=False,
            width=800,
            height=800,
            fieldOfView=90
        )
        
        # Setup Top-Down Camera
        event = self.controller.step(action="GetMapViewCameraProperties")
        event = self.controller.step(action="AddThirdPartyCamera", **event.metadata["actionReturn"])
        
        # Get Reachable Positions (Navigation Grid)
        self.reachable_positions_ = self.controller.step(action="GetReachablePositions").metadata["actionReturn"]
        self.reachable_positions = [(p["x"], p["y"], p["z"]) for p in self.reachable_positions_]
        
        self.img_counter = 0
        print(f"KARMA Simulator Ready. Scene: {scene_name}")

    def _cleanup_folders(self):
        base_path = os.path.dirname(__file__)
        self.agent_dir = os.path.join(base_path, "agent_1")
        if os.path.exists(self.agent_dir):
            shutil.rmtree(self.agent_dir)
        os.makedirs(self.agent_dir)

    def _save_frame(self, event):
        cv2_img = event.cv2img
        f_name = os.path.join(self.agent_dir, f"Action_{self.img_counter:04d}_0_normal.png")
        cv2.imwrite(f_name, cv2_img)
        self.img_counter += 1

    def get_scene_entities(self, all_objects=False):
        """Returns entities for KG updates."""
        objects = self.controller.last_event.metadata['objects']
        entities = []
        for obj in objects:
            if all_objects or obj['visible']:
                entities.append({
                    'name': obj['objectId'],
                    'type': obj['objectType'],
                    'position': [obj['position']['x'], obj['position']['y'], obj['position']['z']],
                    'attributes': {
                        'isPicked': 1.0 if obj['isPickedUp'] else 0.0,
                        'isOpen': 1.0 if obj['isOpen'] else 0.0,
                        'isSliced': 1.0 if obj['isSliced'] else 0.0,
                        'isToggled': 1.0 if obj['isToggled'] else 0.0
                    }
                })
        return entities

    def get_robot_position(self):
        pos = self.controller.last_event.metadata['agent']['position']
        return [pos['x'], pos['y'], pos['z']]

    # --- KARMA NAVIGATION LOGIC ---
    def _closest_node(self, node, nodes):
        nodes_arr = np.array(nodes)
        dists = distance.cdist([node], nodes_arr)[0]
        closest_idx = np.argmin(dists)
        return nodes_arr[closest_idx]

    def _rotate_to_face(self, target_pos):
        """Calculates angle and rotates robot to face target."""
        agent = self.controller.last_event.metadata['agent']
        robot_pos = agent['position']
        robot_rot = agent['rotation']['y']

        # Vector to target
        dx = target_pos[0] - robot_pos['x']
        dz = target_pos[2] - robot_pos['z']
        
        # Calculate angle (AI2-THOR 0 is +z, 90 is +x)
        target_angle = math.degrees(math.atan2(dx, dz))
        if target_angle < 0: target_angle += 360
        
        diff = target_angle - robot_rot
        if diff > 180: diff -= 360
        if diff < -180: diff += 360
        
        # Rotate in steps
        while abs(diff) > 10:
            action = "RotateRight" if diff > 0 else "RotateLeft"
            self.controller.step(action=action, degrees=20)
            self._save_frame(self.controller.last_event)
            # Re-calculate difference
            current_rot = self.controller.last_event.metadata['agent']['rotation']['y']
            diff = target_angle - current_rot
            if diff > 180: diff -= 360
            if diff < -180: diff += 360

    def _go_to_object(self, target_name):
        # 1. Find Object
        objs = self.controller.last_event.metadata["objects"]
        target_obj = next((o for o in objs if re.match(target_name, o["objectId"], re.IGNORECASE)), None)
        
        if not target_obj:
            print(f"Navigation Failed: {target_name} not found.")
            return False

        # 2. Get Position & Closest Node
        obj_center = target_obj["axisAlignedBoundingBox"]["center"]
        dest_pos = [obj_center['x'], obj_center['y'], obj_center['z']]
        crp = self._closest_node(dest_pos, self.reachable_positions)
        
        # 3. Move (Using ObjectNavExpertAction for smooth pathfinding)
        # Note: We simulate the KARMA logic of "Move -> Rotate"
        print(f"Moving to {target_name} at {crp}")
        action = dict(action='ObjectNavExpertAction', position=dict(x=crp[0], y=crp[1], z=crp[2]))
        event = self.controller.step(action)
        self._save_frame(event)

        # 4. Rotate to face object
        self._rotate_to_face(dest_pos)
        
        return event.metadata['lastActionSuccess']

    # --- KARMA OBJECT SKILLS ---
    
    def _interact(self, action_name, target_name):
        """Generic handler for Pick, Open, Close, Slice, Toggle."""
        objs = self.controller.last_event.metadata["objects"]
        target_id = next((o["objectId"] for o in objs if re.match(target_name, o["objectId"], re.IGNORECASE)), None)

        if not target_id:
            print(f"Interaction Failed: Object {target_name} not found.")
            return False

        print(f"Action: {action_name} -> {target_id}")
        
        # Map generic names to THOR actions
        thor_action = action_name
        if action_name == "Pick": thor_action = "PickupObject"
        elif action_name == "Place": thor_action = "PutObject" # Requires special handling usually
        elif action_name == "ToggleOn": thor_action = "ToggleObjectOn"
        elif action_name == "ToggleOff": thor_action = "ToggleObjectOff"
        elif action_name == "Slice": thor_action = "SliceObject"
        elif action_name == "Break": thor_action = "BreakObject"
        elif action_name == "Open": thor_action = "OpenObject"
        elif action_name == "Close": thor_action = "CloseObject"

        # Execute
        if action_name == "Place":
             # Special Place Logic (Teleport for robustness in demo)
             event = self.controller.step(action="PutObject", objectId=target_id, forceAction=True)
             if not event.metadata['lastActionSuccess']:
                 # If standard place fails, try teleporting item to receptacle
                 held = next((o for o in objs if o['isPickedUp']), None)
                 t_obj = next((o for o in objs if o['objectId'] == target_id), None)
                 if held and t_obj:
                     self.controller.step(action="PlaceObjectAtPoint", objectId=held['objectId'], position=t_obj['position'])
        else:
            # Standard Action
            event = self.controller.step(action=thor_action, objectId=target_id, forceAction=True)

        self._save_frame(self.controller.last_event)
        return self.controller.last_event.metadata['lastActionSuccess']

    def execute_action(self, action_triplet):
        relation = action_triplet[1]
        target = action_triplet[2]
        
        try:
            if relation == "MoveTo":
                return self._go_to_object(target)
            else:
                return self._interact(relation, target)
        except Exception as e:
            print(f"Error executing {relation}: {e}")
            return False

    def generate_video(self, output_path, frame_rate=5):
        vid_folder = self.agent_dir
        cmd = [
            'ffmpeg', '-y', '-framerate', str(frame_rate),
            '-i', f'{vid_folder}/Action_%04d_0_normal.png',
            '-pix_fmt', 'yuv420p', output_path
        ]
        subprocess.call(cmd)
        print(f"Video saved: {output_path}")