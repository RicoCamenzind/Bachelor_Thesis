import requests
from bs4 import BeautifulSoup
import time
import json
import csv
from urllib.parse import urljoin
from dataclasses import dataclass, asdict
from typing import Optional, List


@dataclass
class Project:
    """Data class to store project information"""
    title: str
    url: str
    date: Optional[str] = None
    content: Optional[str] = None


class SotomoScraper:
    """Scraper for sotomo.ch projects page"""
    
    def __init__(self):
        self.base_url = "https://sotomo.ch"
        self.projects_url = "https://sotomo.ch/site/projekte/"
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
            'Accept-Language': 'de-DE,de;q=0.9,en-US;q=0.8,en;q=0.7',
        })
        self.delay = 1.5  # Delay between requests (be respectful)
    
    def get_page(self, url: str) -> Optional[BeautifulSoup]:
        """Fetch a page and return BeautifulSoup object"""
        try:
            response = self.session.get(url, timeout=30)
            response.raise_for_status()
            return BeautifulSoup(response.content, 'lxml')
        except requests.RequestException as e:
            print(f"  Error fetching {url}: {e}")
            return None
    
    def get_all_projects_from_list(self) -> List[dict]:
        """Get all projects from the main projects page"""
        
        soup = self.get_page(self.projects_url)
        if not soup:
            return []
        
        projects_data = []
        
        # Find the project table and iterate over rows
        # Each <tr class="link"> is a project
        project_rows = soup.select('table.project-table tbody tr.link')
        
        print(f"  Found {len(project_rows)} project rows")
        
        for row in project_rows:
            # Extract title - it's in td.project-title
            title_cell = row.select_one('td.project-title')
            title = title_cell.get_text(strip=True) if title_cell else None
            
            # Extract URL - it's in the <a> inside the title cell
            url = None
            if title_cell:
                link = title_cell.find('a', href=True)
                if link:
                    url = link['href']
            
            # Extract date - it's in td.project-year (sibling cell in same row)
            date_cell = row.select_one('td.project-year')
            date = date_cell.get_text(strip=True) if date_cell else None
            
            # Bonus: Extract customer too if you want
            customer_cell = row.select_one('td.project-customer')
            customer = customer_cell.get_text(strip=True) if customer_cell else None
            
            if title and url:
                projects_data.append({
                    'title': title,
                    'url': url,
                    'date': date,
                    # 'customer': customer,  # Uncomment if you want this
                })
        
        print(f"  Returning {len(projects_data)} projects")
        return projects_data
    
    def get_project_content(self, url: str) -> Optional[str]:
        """Get the full content from an individual project page"""
        
        soup = self.get_page(url)
        if not soup:
            return None
        
        # Find project content using the specific class
        content_element = soup.select_one('.project-content')
        
        if content_element:
            # Get clean text content
            return content_element.get_text(separator='\n', strip=True)
        
        return None
    
    def scrape_all_projects(self) -> List[Project]:
        """Main method to scrape all projects with their full content"""
        
        print("=" * 60)
        print("  SOTOMO PROJECTS SCRAPER")
        print("=" * 60)
        
        # Step 1: Get all project links from main page
        print("\nFetching projects list...")
        projects_data = self.get_all_projects_from_list()
        
        if not projects_data:
            print("No projects found!")
            return []
        
        print(f"Found {len(projects_data)} projects\n")
        
        # Step 2: Scrape each project's individual page
        print("Scraping individual project pages...\n")
        
        all_projects = []
        
        for i, project_info in enumerate(projects_data, 1):
            title_preview = project_info['title'][:40] + "..." if len(project_info['title']) > 40 else project_info['title']
            print(f"  [{i:3}/{len(projects_data)}] {title_preview}")
            
            # Get full content from project page
            content = self.get_project_content(project_info['url'])
            
            project = Project(
                title=project_info['title'],
                url=project_info['url'],
                date=project_info['date'],
                content=content
            )
            
            all_projects.append(project)
            
            # Be respectful - add delay between requests
            time.sleep(self.delay)
        
        print(f"\nSuccessfully scraped {len(all_projects)} projects")
        return all_projects
    
    def save_to_json(self, projects: List[Project], filename: str = 'data/scraped_data/sotomo_projects.json'):
        """Save projects to JSON file"""
        data = [asdict(p) for p in projects]
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        print(f"Saved to {filename}")
    
    def save_to_csv(self, projects: List[Project], filename: str = 'data/scraped_data/sotomo_projects.csv'):
        """Save projects to CSV file"""
        if not projects:
            return
        
        data = [asdict(p) for p in projects]
        
        with open(filename, 'w', encoding='utf-8', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=data[0].keys())
            writer.writeheader()
            writer.writerows(data)
        
        print(f"Saved to {filename}")








    def debug_page_structure(self):
        """Debug method to understand the page structure"""
        soup = self.get_page(self.projects_url)
        if not soup:
            print("Failed to fetch page")
            return
        
        print("=" * 60)
        print("  DEBUG: Page Structure Analysis")
        print("=" * 60)
        
        # Find all project-title elements
        titles = soup.select('.project-title')
        print(f"\n Found {len(titles)} elements with class 'project-title'")
        
        # Find all project-year elements
        years = soup.select('.project-year, [class*="project-year"]')
        print(f" Found {len(years)} elements with class containing 'project-year'")
        
        # Show first few titles and their parent structure
        print("\n First 3 project titles and their parent chain:")
        for i, title in enumerate(titles[:3], 1):
            print(f"\n  {i}. Title: {title.get_text(strip=True)[:50]}")
            print(f"     Tag: <{title.name}> class={title.get('class')}")
            
            # Walk up the parent chain
            parent = title.parent
            depth = 0
            while parent and depth < 6:
                parent_classes = parent.get('class', [])
                print(f"     {'  ' * depth}↑ <{parent.name}> class={parent_classes}")
                parent = parent.parent
                depth += 1
        
        # Show first few years
        print("\n First 3 year elements:")
        for i, year in enumerate(years[:3], 1):
            print(f"  {i}. Year: {year.get_text(strip=True)}")
            print(f"     Tag: <{year.name}> class={year.get('class')}")
            parent = year.parent
            if parent:
                print(f"     Parent: <{parent.name}> class={parent.get('class', [])}")
        
        # Try to find common container patterns
        print("\n Potential container classes found:")
        all_classes = set()
        for el in soup.find_all(class_=True):
            for cls in el.get('class', []):
                if 'project' in cls.lower() or 'item' in cls.lower() or 'card' in cls.lower():
                    all_classes.add(cls)
        for cls in sorted(all_classes):
            count = len(soup.select(f'.{cls}'))
            print(f"   .{cls}: {count} elements")
        
        # Show raw HTML of first project area
        print("\n Raw HTML around first project title:")
        if titles:
            # Get a broader context
            container = titles[0]
            for _ in range(4):  # Go up 4 levels
                if container.parent:
                    container = container.parent
            # Print truncated HTML
            html_str = str(container)[:2000]
            print(html_str)
            print("..." if len(str(container)) > 2000 else "")






def main():
    scraper = SotomoScraper()
    projects = scraper.scrape_all_projects()
    
    if projects:
        # Save results
        scraper.save_to_json(projects)
        scraper.save_to_csv(projects)
        
        # Print summary
        print("\n" + "=" * 60)
        print("  RESULTS PREVIEW")
        print("=" * 60)
        
        for i, p in enumerate(projects[:5], 1):
            print(f"\n{i}. {p.title}")
            print(f"   Date: {p.date or 'N/A'}")
            print(f"   URL: {p.url}")
            if p.content:
                content_preview = p.content[:150].replace('\n', ' ')
                print(f"   📝 Content: {content_preview}...")
        
        if len(projects) > 5:
            print(f"\n   ... and {len(projects) - 5} more projects")
        
        print("\n" + "=" * 60)
        print(f"  Total: {len(projects)} projects saved")
        print("=" * 60)


if __name__ == "__main__":
    main()