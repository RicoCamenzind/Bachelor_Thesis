import json
import numpy as np
import matplotlib.pyplot as plt
from sentence_transformers import SentenceTransformer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from collections import defaultdict


def load_surveys_filtered(main_filepath: str, filled_filepath: str) -> list[dict]:
    """
    Load surveys from main file, filtering to only include those identified as filled.
    
    Args:
        main_filepath: Path to main JSON file with all survey data including content
        filled_filepath: Path to JSON file identifying which surveys have descriptions
    
    Returns:
        List of surveys that have descriptions
    """
    # Load the main survey data
    with open(main_filepath, "r", encoding="utf-8") as f:
        all_surveys = json.load(f)
    
    # Load the filled surveys metadata (to know which ones to keep)
    with open(filled_filepath, "r", encoding="utf-8") as f:
        filled_metadata = json.load(f)
    
    # Create a set of URLs or titles from filled surveys for quick lookup
    filled_identifiers = set()
    for survey in filled_metadata:
        # Use URL as primary identifier, fall back to title if URL not available
        identifier = survey.get("url") or survey.get("title")
        if identifier:
            filled_identifiers.add(identifier)
    
    # Filter the main surveys to only include filled ones
    filtered_surveys = []
    excluded_count = 0
    
    for survey in all_surveys:
        # Check if this survey is in the filled list
        survey_identifier = survey.get("url") or survey.get("title")
        
        if survey_identifier in filled_identifiers:
            # Double-check that it actually has content
            content = (survey.get("content") or "").strip()
            if content:
                filtered_surveys.append(survey)
            else:
                print(f"Warning: Survey '{survey.get('title', 'Unknown')}' marked as filled but has no content")
        else:
            excluded_count += 1
    
    print(f"Loaded {len(filtered_surveys)} surveys with descriptions")
    print(f"Excluded {excluded_count} surveys without descriptions")
    
    return filtered_surveys


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    """Split text into overlapping chunks."""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap
    
    return chunks


def generate_embeddings(model: SentenceTransformer, surveys: list[dict]) -> np.ndarray:
    """Generate embeddings for all surveys, handling long content."""
    embeddings = []
    
    for survey in surveys:
        title = survey.get("title", "")
        content = (survey.get("content") or "").strip()
        
        full_text = f"{title}: {content}" if content else title
        
        # Chunk long text
        if len(full_text) > 500:
            chunks = chunk_text(full_text, chunk_size=500, overlap=50)
            chunk_embeddings = model.encode(chunks)
            embedding = np.mean(chunk_embeddings, axis=0)
        else:
            embedding = model.encode(full_text)
        
        embeddings.append(embedding)
    
    return np.array(embeddings)


def find_optimal_clusters(embeddings: np.ndarray, k_min: int = 4, k_max: int = 15) -> tuple[int, list]:
    """Find optimal number of clusters using silhouette score."""
    k_max = min(k_max, len(embeddings) - 1)
    
    if k_max < k_min:
        print(f"Warning: Not enough data points for clustering (need at least {k_min + 1})")
        return k_min, []
    
    k_range = range(k_min, k_max + 1)
    scores = []
    
    print("\nFinding optimal number of clusters...")
    print("-" * 40)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)
        score = silhouette_score(embeddings, labels)
        scores.append(score)
        print(f"  k={k:2d}  │  silhouette score = {score:.4f}")
    
    best_k = list(k_range)[np.argmax(scores)]
    print("-" * 40)
    print(f"✓ Optimal clusters: {best_k}\n")
    
    return best_k, list(zip(k_range, scores))


def plot_silhouette_scores(scores: list[tuple], optimal_k: int, save_path: str = None):
    """Visualize silhouette scores."""
    if not scores:
        return
        
    k_values, score_values = zip(*scores)
    
    plt.figure(figsize=(10, 6))
    plt.plot(k_values, score_values, 'bo-', linewidth=2, markersize=8)
    plt.axvline(x=optimal_k, color='r', linestyle='--', label=f'Optimal k={optimal_k}')
    plt.xlabel('Number of Clusters (k)', fontsize=12)
    plt.ylabel('Silhouette Score', fontsize=12)
    plt.title('Finding Optimal Number of Clusters (Filled Surveys Only)', fontsize=14)
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.xticks(k_values)
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
    
    plt.show()


def display_results(surveys: list[dict], labels: np.ndarray):
    """Display clustered surveys."""
    clusters = defaultdict(list)
    
    for i, label in enumerate(labels):
        clusters[label].append({
            "title": surveys[i]["title"],
            "date": surveys[i].get("date", "N/A"),
            "content_length": len(surveys[i].get("content", ""))
        })
    
    print("=" * 60)
    print("CLUSTERING RESULTS (Filled Surveys Only)")
    print("=" * 60)
    
    for cluster_id in sorted(clusters.keys()):
        items = clusters[cluster_id]
        print(f"\nCluster {cluster_id} ({len(items)} surveys)")
        print("-" * 40)
        for item in items:
            length_info = f" ({item['content_length']} chars)"
            print(f"   • {item['title']} [{item['date']}]{length_info}")


def save_results(surveys: list[dict], labels: np.ndarray, output_path: str):
    """Save clustering results to JSON."""
    results = []
    
    for i, survey in enumerate(surveys):
        results.append({
            "title": survey["title"],
            "url": survey.get("url"),
            "date": survey.get("date"),
            "content_length": len(survey.get("content", "")),
            "cluster": int(labels[i])
        })
    
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)
    
    print(f"\nResults saved to: {output_path}")


def main():
    # Configuration
    INPUT_FILE = "sotomo_projects.json"  # Main file with all survey data including content
    FILLED_METADATA_FILE = "filled_projects.json"  # File identifying which surveys have descriptions
    OUTPUT_FILE = "clustered_surveys_filled.json"
    PLOT_FILE = "silhouette_plot_filled.png"
    
    # 1. Load data (only surveys identified as filled)
    print("Loading surveys with descriptions...")
    surveys = load_surveys_filtered(INPUT_FILE, FILLED_METADATA_FILE)
    
    if len(surveys) == 0:
        print("Error: No surveys with descriptions found!")
        return
    
    print(f"Processing {len(surveys)} surveys with descriptions\n")
    
    # 2. Generate embeddings (with chunking for long text)
    print("Generating embeddings...")
    model = SentenceTransformer('all-mpnet-base-v2')  # Better for longer text
    embeddings = generate_embeddings(model, surveys)
    print(f"Embeddings shape: {embeddings.shape}\n")
    
    # 3. Find optimal clusters
    optimal_k, scores = find_optimal_clusters(embeddings, k_min=4, k_max=min(30, len(surveys) - 1))
    
    if not scores:
        print("Error: Not enough data for clustering analysis")
        return
    
    # 4. Plot
    plot_silhouette_scores(scores, optimal_k, save_path=PLOT_FILE)
    
    # 5. Cluster
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(embeddings)
    
    # 6. Display & save
    display_results(surveys, labels)
    save_results(surveys, labels, OUTPUT_FILE)


if __name__ == "__main__":
    main()