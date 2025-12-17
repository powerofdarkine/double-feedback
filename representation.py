# import torch
# import torch.nn as nn
# import numpy as np

# class AttributeProjector(nn.Module):
#     def __init__(self, input_dim):
#         super().__init__()
#         self.fc = nn.Sequential(nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, 8))
#     def forward(self, x): return self.fc(x)

# class DistributedRepresentation:
#     def __init__(self):
#         # We use a simple projector for the 'state' scalar (0 or 1)
#         self.state_proj = AttributeProjector(1) 

#     def verify_scene_effect(self, current_entities, target_description):
#         """
#         Effect Verification[cite: 245].
#         Calculates difference between Current Scene and Target Scene.
#         """
#         errors = []
#         for target in target_description:
#             t_name = target['name']
#             # Fuzzy match the entity name
#             curr_obj = next((e for e in current_entities if t_name.lower() in e['name'].lower()), None)
            
#             if not curr_obj:
#                 errors.append(f"Entity {t_name} missing from scene.")
#                 continue
                
#             for attr, expected_val in target['attributes'].items():
#                 real_val = curr_obj['attributes'].get(attr, 0.0)
#                 # Check absolute difference
#                 if abs(real_val - expected_val) > 0.1:
#                     errors.append(f"{t_name} {attr}: Expected {expected_val}, Got {real_val}")
                    
#         return len(errors) == 0, "; ".join(errors)

import torch
import torch.nn as nn

class AttributeProjector(nn.Module):
    def __init__(self, input_dim):
        super().__init__()
        self.fc = nn.Sequential(nn.Linear(input_dim, 16), nn.ReLU(), nn.Linear(16, 8))
    def forward(self, x): return self.fc(x)

class DistributedRepresentation:
    def __init__(self):
        self.state_proj = AttributeProjector(1) 

    def verify_scene_effect(self, current_entities, target_description):
        """
        Effect Verification.
        Checks if the current scene matches the parsed goal conditions.
        """
        errors = []
        for target in target_description:
            t_name = target['name']
            
            # 1. Find the object in the current scene
            curr_obj = next((e for e in current_entities if t_name.lower() in e['name'].lower()), None)
            
            if not curr_obj:
                errors.append(f"Entity '{t_name}' missing from scene.")
                continue
            
            # 2. Verify Attributes (e.g., isSliced, isDirty)
            for attr, expected_val in target.get('attributes', {}).items():
                real_val = curr_obj['attributes'].get(attr, 0.0)
                if abs(real_val - expected_val) > 0.1:
                    errors.append(f"{t_name} {attr}: Expected {expected_val}, Got {real_val}")

            # 3. Verify Relations (e.g., ON table, INSIDE sink)
            expected_parent = target.get('relations', {}).get('parent')
            if expected_parent:
                parents = curr_obj.get('parents', [])
                # Check if any parent ID contains the expected parent name (fuzzy match)
                found_parent = any(expected_parent.lower() in p.lower() for p in parents)
                if not found_parent:
                    errors.append(f"{t_name} NOT ON/INSIDE {expected_parent} (Actual: {parents})")

        if len(errors) == 0:
            return True, "Task Completed Successfully."
        else:
            return False, "; ".join(errors)