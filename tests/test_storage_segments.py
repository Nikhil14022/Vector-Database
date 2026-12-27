from src.segment import Segment
from src.storage import VectorStorage
import numpy as np
import shutil
import os
import traceback
import glob

def test_segments():
    try:
        print("Testing Segment Storage...")
        
        dim = 4
        cap = 50
        path = "tests/temp_storage_seg"
        
        # Cleanup
        if os.path.exists(path + "_seg0.vec"):
            # Manual cleanup of potential segment files
            for f in glob.glob(path + "*"):
                try:
                    os.remove(f)
                except:
                    pass
                
        storage = VectorStorage(dim, initial_capacity=cap, use_memmap=True, memmap_path=path)
        
        # 1. Add 120 vectors -> Should require 3 segments (50, 50, 20)
        print(f"Adding 120 vectors (Seg Cap {cap})...")
        v = np.random.rand(120, dim).astype(np.float32)
        ids = np.arange(120)
        
        storage.add(v, ids)
        
        print(f"Total Segments: {len(storage.segments)}")
        if len(storage.segments) == 3:
            print("Success: 3 Segments created.")
        else:
            print(f"Failure: Expected 3 segments, got {len(storage.segments)}")
            for s in storage.segments:
                print(f"Segment {s.segment_id}: Size {s.size}")
            
        # 2. Check content
        print("Checking content integrity...")
        # Index 10 (Seg 0)
        val0 = storage.get_vectors(10)
        if np.allclose(val0, v[10]):
            print("Index 10 OK")
        else:
            print(f"Index 10 Mismatch: {val0} vs {v[10]}")
            
        # Index 60 (Seg 1, offset 10)
        val1 = storage.get_vectors(60)
        if np.allclose(val1, v[60]):
            print("Index 60 OK")
        else:
            print(f"Index 60 Mismatch: {val1} vs {v[60]}")
            
        # Index 110 (Seg 2, offset 10)
        val2 = storage.get_vectors(110)
        if np.allclose(val2, v[110]):
            print("Index 110 OK")
        else:
            print(f"Index 110 Mismatch: {val2} vs {v[110]}")
            
        # 3. Persistence Check
        print("Checking Persistence (Re-load)...")
        # Ensure segments are flushed
        for s in storage.segments:
            s.flush()
        del storage # Close
        
        storage2 = VectorStorage(dim, initial_capacity=cap, use_memmap=True, memmap_path=path)
        print(f"Loaded Segments: {len(storage2.segments)}")
        if len(storage2.segments) == 3:
             print("Persistence Success.")
        else:
             print("Persistence Failure.")
             
        # 4. Check ID Map
        print(f"ID Map Size: {len(storage2.id_map)}")
        if len(storage2.id_map) == 120:
            print("ID Map Rebuilt OK")
        else:
            print(f"ID Map Failed: {len(storage2.id_map)}")

        # Cleanup
        del storage2
        for f in glob.glob(path + "*"):
            try:
                os.remove(f)
            except:
                pass
                
    except Exception:
        traceback.print_exc()

if __name__ == "__main__":
    test_segments()
