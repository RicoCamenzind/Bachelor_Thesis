import json
from typing import List, Dict, Optional
from dataclasses import dataclass


def analyze_empty_projects(json_file: str = 'sotomo_projects.json') -> Dict:
    """
    Reads the scraped projects JSON and identifies projects with empty content.
    
    Returns a dictionary with analysis results.
    """
    
    # Load the JSON file
    try:
        with open(json_file, 'r', encoding='utf-8') as f:
            projects = json.load(f)
    except FileNotFoundError:
        print(f"File not found: {json_file}")
        return {}
    except json.JSONDecodeError:
        print(f"Invalid JSON in file: {json_file}")
        return {}
    
    # Categorize projects
    empty_projects = []
    valid_projects = []
    
    for project in projects:
        title = project.get('title', 'Unknown')
        url = project.get('url', '')
        date = project.get('date', 'N/A')
        content = project.get('content')
        
        # Check if content is empty/missing
        is_empty = (
            content is None or
            content == '' or
            (isinstance(content, str) and content.strip() == '')
        )
        
        # Keep ALL fields including content
        project_info = {
            'title': title,
            'url': url,
            'date': date,
            'content': content
        }
        
        if is_empty:
            empty_projects.append(project_info)
        else:
            valid_projects.append(project_info)
    
    # Build results
    results = {
        'total_projects': len(projects),
        'valid_count': len(valid_projects),
        'empty_count': len(empty_projects),
        'empty_percentage': round(len(empty_projects) / len(projects) * 100, 1) if projects else 0,
        'empty_projects': empty_projects,
        'valid_projects': valid_projects
    }
    
    return results


def print_empty_projects_report(json_file: str = 'sotomo_projects.json'):
    """
    Prints a formatted report of projects with empty content.
    """
    
    results = analyze_empty_projects(json_file)
    
    if not results:
        return
    
    print("=" * 70)
    print("  EMPTY PROJECTS REPORT")
    print("=" * 70)
    
    # Summary
    print("\nSUMMARY")
    print(f"   Total projects:    {results['total_projects']}")
    print(f"   With content:      {results['valid_count']}")
    print(f"   Empty/missing:     {results['empty_count']}")
    print(f"   Empty percentage:  {results['empty_percentage']}%")
    
    # List empty projects
    if results['empty_projects']:
        print(f"\nPROJECTS WITH EMPTY CONTENT ({results['empty_count']}):")
        print("-" * 70)
        
        for i, project in enumerate(results['empty_projects'], 1):
            print(f"\n   {i}. {project['title']}")
            print(f"      Date: {project['date']}")
            print(f"      URL:  {project['url']}")
    else:
        print("\nAll projects have content!")
    
    print("\n" + "=" * 70)


def export_empty_projects(json_file: str = 'sotomo_projects.json', 
                          output_file: str = 'empty_projects.json'):
    """
    Exports only the empty projects to a separate JSON file (with all fields).
    """
    
    results = analyze_empty_projects(json_file)
    
    if not results:
        return
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(results['empty_projects'], f, ensure_ascii=False, indent=2)
    
    print(f"Exported {results['empty_count']} empty projects to {output_file}")


def export_projects(json_file: str = 'sotomo_projects.json', 
                    output_file: str = 'projects_with_description.json',
                    include_content_length: bool = False):
    """
    Exports only the projects containing a description (with full content).
    
    Args:
        json_file: Input JSON file path
        output_file: Output JSON file path
        include_content_length: If False, removes the content_length field from output
    """
    
    results = analyze_empty_projects(json_file)
    
    if not results:
        return
    
    # Optionally clean up the output by removing content_length
    export_data = results['valid_projects']
    
    if not include_content_length:
        export_data = [
            {k: v for k, v in project.items() if k != 'content_length'}
            for project in export_data
        ]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(export_data, f, ensure_ascii=False, indent=2)
    
    print(f"Exported {results['valid_count']} projects to {output_file}")


def get_empty_project_urls(json_file: str = 'sotomo_projects.json') -> List[str]:
    """
    Returns a simple list of URLs for projects with empty content.
    Useful for re-scraping or manual checking.
    """
    
    results = analyze_empty_projects(json_file)
    
    if not results:
        return []
    
    return [project['url'] for project in results['empty_projects']]


# ============================================================
# MAIN EXECUTION
# ============================================================

if __name__ == "__main__":
    # Print the full report
    print_empty_projects_report('data/scraped_data/sotomo_projects.json')
    
    # Get just the URLs (for re-scraping)
    empty_urls = get_empty_project_urls('data/scraped_data/sotomo_projects.json')
    
    if empty_urls:
        print("\nURLs to check manually:")
        for url in empty_urls:
            print(f"   {url}")
    
    # Export empty projects to separate file
    export_empty_projects('data/scraped_data/sotomo_projects.json', 'data/scraped_data/empty_projects.json')
    
    # Export valid projects WITH content (no content_length field)
    export_projects('data/scraped_data/sotomo_projects.json', 'data/scraped_data/filled_projects.json')