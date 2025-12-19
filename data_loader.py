import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
import config

class DataLoader:
    def __init__(self, data_root=None):
        # Paths from Config
        self.movies_csv = config.MOVIES_CSV_PATH
        self.movies_img_dir = config.POSTERS_DIR_PATH
        self.actors_dir = config.ACTORS_DIR_PATH

        self.movies_df = None
        self.actors_df = None

        self.movies_df = None
        self.actors_df = None

    def load_data(self):
        """Loads both movie and actor metadata."""
        self._ensure_mock_data()
        
        # Load Movies
        if os.path.exists(self.movies_csv):
            self.movies_df = pd.read_csv(self.movies_csv)
            # Ensure columns exist or map them
            # User said: name, imdb_id, synopsis, cast
            # standardized columns: title, id, synopsis, cast, poster_path, genre
            
            # Renaming for consistency with rest of app
            rename_map = {}
            if 'name' in self.movies_df.columns: rename_map['name'] = 'title'
            if 'imdb_id' in self.movies_df.columns: rename_map['imdb_id'] = 'id'
            if 'plot_synopsis' in self.movies_df.columns: rename_map['plot_synopsis'] = 'synopsis'
            if 'tags' in self.movies_df.columns and 'genre' not in self.movies_df.columns: rename_map['tags'] = 'genre'
            self.movies_df.rename(columns=rename_map, inplace=True)
            
            # Genre might be missing in user description, handling gracefully
            if 'genre' not in self.movies_df.columns:
                self.movies_df['genre'] = "Unknown"
                
            # Optimuzed Poster Finding (List dir once instead of 6000x3 OS calls)
            print("Indexing poster directory...")
            available_posters = set(os.listdir(self.movies_img_dir)) if os.path.exists(self.movies_img_dir) else set()
            
            def find_poster_optimized(row):
                mid = str(row['id'])
                for ext in ['.jpg', '.png', '.jpeg']:
                    fname = f"{mid}{ext}"
                    if fname in available_posters:
                        return fname
                return None
            
            tqdm.pandas(desc="Mapping Posters")
            self.movies_df['poster_path'] = self.movies_df.progress_apply(find_poster_optimized, axis=1)
            # Filter out movies without posters? Or keep them? Keeping for now.
        
        # Load Actors (Crawl folders)
        # Structure: actors_dir / Actor Name / images...
        actors_data = []
        if os.path.exists(self.actors_dir):
            for actor_name in os.listdir(self.actors_dir):
                actor_path = os.path.join(self.actors_dir, actor_name)
                if os.path.isdir(actor_path):
                    # Find first valid image
                    valid_img = None
                    for f in os.listdir(actor_path):
                        if f.lower().endswith(('.png', '.jpg', '.jpeg')):
                            valid_img = os.path.join(actor_name, f) # Relative to actors_dir
                            break
                    
                    if valid_img:
                        actors_data.append({
                            "name": actor_name,
                            "image_path": valid_img, 
                            "known_for": "Drama" # Placeholder since we don't have this metadata from folder structure
                        })
        
        self.actors_df = pd.DataFrame(actors_data)
        
        print(f"Loaded {len(self.movies_df) if self.movies_df is not None else 0} movies and {len(self.actors_df)} actors.")
        return self.movies_df, self.actors_df

    def get_poster_path(self, filename):
        if filename is None: return "missing.jpg"
        return os.path.join(self.movies_img_dir, filename)

    def get_actor_image_path(self, filename):
        return os.path.join(self.actors_dir, filename)

    def _ensure_mock_data(self):
        """Creates dummy folder structure and CSVs if missing."""
        if os.path.exists(self.movies_csv) and os.path.exists(self.actors_dir):
            return

        print("Generating mock dataset...")
        os.makedirs(self.movies_img_dir, exist_ok=True)
        os.makedirs(self.actors_dir, exist_ok=True)

        # Mock Movies
        movies = [
            {"name": "Star Battles", "imdb_id": "tt001", "synopsis": "Rebels fight an empire in space.", "genre": "Sci-Fi", "cast": "Mark Hamill, Harrison Ford"},
            {"name": "The Detective", "imdb_id": "tt002", "synopsis": "A gritty study of crime in the city.", "genre": "Thriller, Crime", "cast": "Al Pacino, Robert De Niro"},
            {"name": "Love Story", "imdb_id": "tt003", "synopsis": "A romantic summer in Italy.", "genre": "Romance", "cast": "Leonardo DiCaprio, Kate Winslet"}
        ]
        
        pd.DataFrame(movies).to_csv(self.movies_csv, index=False)

        # Mock Posters
        for m in movies:
            Image.new('RGB', (300, 450), color='blue').save(os.path.join(self.movies_img_dir, f"{m['imdb_id']}.jpg"))
        
        # Mock Actors (Folders)
        mock_actors = ["Mark Hamill", "Al Pacino", "Leonardo DiCaprio"]
        for actor in mock_actors:
            actor_path = os.path.join(self.actors_dir, actor)
            os.makedirs(actor_path, exist_ok=True)
            Image.new('RGB', (200, 200), color='green').save(os.path.join(actor_path, "headshot.jpg"))

if __name__ == "__main__":
    dl = DataLoader()
    m_df, a_df = dl.load_data()
    print(m_df.head())
    print(a_df.head())
