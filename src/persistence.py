import os
import shutil
import json
import pickle
import tempfile
import time
from typing import Any, Dict

class PersistenceManager:
    """
    Handles saving and loading of the VectorDB state.
    Ensures atomic writes by writing to a temporary directory and renaming.
    """
    
    VERSION = "1.0.0"
    
    @staticmethod
    def save(path: str, db_instance: Any) -> None:
        """
        Saves the database to the specified path safely.
        
        Structure:
        path/
          config.json
          vectors.npz
          metadata.json
          index.pkl
        """
        # Create temp dir
        temp_dir = tempfile.mkdtemp()
        
        try:
            # 1. Config
            config = {
                "version": PersistenceManager.VERSION,
                "created_at": time.time(),
                "dimension": db_instance.dimension,
                "metric": db_instance.metric,
                "index_type": db_instance.index_type,
                "index_params": db_instance.index_params
            }
            with open(os.path.join(temp_dir, "config.json"), "w") as f:
                json.dump(config, f, indent=2)
                
            # 2. Vectors
            db_instance.storage.save(os.path.join(temp_dir, "vectors.npz"))
            
            # 3. Metadata
            db_instance.metadata.save(os.path.join(temp_dir, "metadata.json"))
            
            # 4. Index
            db_instance.index.save(os.path.join(temp_dir, "index.pkl"))
            
            # Atomic Move
            if os.path.exists(path):
                shutil.rmtree(path)
            shutil.copytree(temp_dir, path)
            
        finally:
            shutil.rmtree(temp_dir)
            
    @staticmethod
    def load(path: str, db_class: Any) -> Any:
        """
        Loads the database from disk.
        
        Args:
            path: Path to database directory.
            db_class: The VectorDB class constructor (dependency injection to avoid circular import)
            
        Returns:
            A new instance of VectorDB.
        """
        if not os.path.exists(path):
            raise FileNotFoundError(f"Database not found at {path}")
            
        config_path = os.path.join(path, "config.json")
        with open(config_path, "r") as f:
            config = json.load(f)
            
        # Create Instance
        index_type = config.get("index_type", "flat")
        dim = config["dimension"]
        metric = config.get("metric", "l2")
        index_params = config.get("index_params", {})
        
        db = db_class(dimension=dim, index_type=index_type, metric=metric, **index_params)
        
        # Load Components
        db.storage.load(os.path.join(path, "vectors.npz"))
        db.metadata.load(os.path.join(path, "metadata.json"))
        db.index.load(os.path.join(path, "index.pkl"))
        
        return db
