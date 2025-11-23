"""
MCAP Writer for Robot Training Data
Creates MCAP files with visualization markers and metrics
"""

import json
import time
import numpy as np
from typing import List, Dict, Any, Optional
from pathlib import Path


class MCAPWriter:
    """
    Writes training data to MCAP format.
    For simplicity, we'll create a JSON-based MCAP-like structure
    that can be converted to proper MCAP if needed.
    """
    
    def __init__(self, output_file: str):
        self.output_file = Path(output_file)
        self.data = {
            'metadata': {
                'created_at': time.time(),
                'format': 'mcap-like-json',
                'version': '1.0'
            },
            'channels': [],
            'messages': [],
            'metrics': []
        }
        self.timestamps = []
    
    def add_marker_message(self, markers: List[Dict], timestamp: Optional[float] = None):
        """Add visualization markers"""
        if timestamp is None:
            timestamp = time.time()
        
        self.timestamps.append(timestamp)
        
        message = {
            'channel': 'visualization_markers',
            'timestamp': timestamp,
            'data': markers
        }
        self.data['messages'].append(message)
    
    def add_metrics(self, step: int, reward: float, distance: float, 
                   success: bool, episode_length: int):
        """Add training metrics"""
        metric = {
            'step': step,
            'timestamp': time.time(),
            'reward': reward,
            'distance': distance,
            'success': success,
            'episode_length': episode_length
        }
        self.data['metrics'].append(metric)
    
    def save(self):
        """Save MCAP-like data to file"""
        # Save as JSON (can be converted to proper MCAP later)
        output_json = self.output_file.with_suffix('.json')
        with open(output_json, 'w') as f:
            json.dump(self.data, f, indent=2, default=self._json_serializer)
        
        print(f"MCAP data saved to {output_json}")
        print(f"  Messages: {len(self.data['messages'])}")
        print(f"  Metrics: {len(self.data['metrics'])}")
        
        return output_json
    
    def _json_serializer(self, obj):
        """JSON serializer for numpy types"""
        if isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        raise TypeError(f"Type {type(obj)} not serializable")


def create_proper_mcap(output_file: str, json_data_file: str):
    """
    Convert JSON data to proper MCAP format.
    Requires mcap library with ROS2 support.
    """
    try:
        from mcap.writer import Writer as MCAPWriter
        from mcap_ros2.writer import Writer as ROS2Writer
        import struct
        
        # This would require proper ROS2 message definitions
        # For now, we'll keep the JSON format as it's more portable
        print("Note: Full MCAP conversion requires ROS2 message definitions")
        print(f"JSON data available at: {json_data_file}")
        
    except ImportError:
        print("MCAP library not available. Using JSON format.")
        print(f"Data saved to: {json_data_file}")

