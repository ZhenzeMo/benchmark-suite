#!/usr/bin/env python3
"""
Enhanced comment tagger using LLM to extract evidence information from AITA posts.

This script processes user JSON files and tags topics where need_evidence is true.
Each tagged topic gets a new field: warrant_evidence_tagged: true

After processing, generates tagging_summary.json with detailed statistics.

Usage:
  python evidence_tagger.py [--input-dir DIR] [--output-dir DIR] [--model MODEL] [--debug]
  
Default:
  Input: src/data/rawdata/highpriorityUsers
  Output: src/data/highpriorityUsers
"""

import json
import os
import argparse
import logging
import asyncio
from pathlib import Path
from typing import Dict, Any, List, Tuple
from dataclasses import dataclass
from datetime import datetime
from tqdm import tqdm
from dotenv import load_dotenv
from src.utils.llm_utils import LLMClient

# ANSI color codes for terminal output
class Colors:
    HEADER = '\033[95m'
    BLUE = '\033[94m'
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    YELLOW = '\033[93m'
    RED = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

# Load environment variables
load_dotenv(dotenv_path=Path(__file__).parent / '.env')

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('comment_tagger.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


@dataclass
class TaggerConfig:
    """Configuration for comment tagger"""
    input_dir: str = "src/data/rawdata/highpriorityUsers"
    output_dir: str = "src/data/highpriorityUsers"
    model_name: str = "qwen-max"
    temperature: float = 0.3
    max_concurrent: int = 10
    debug_mode: bool = False
    
    def get_model_prefix(self) -> str:
        """Get prefix for field names based on model"""
        # Normalize model name for prefix (remove special chars, lowercase)
        normalized = self.model_name.lower().replace('-', '').replace('/', '_').replace('.', '')
        return normalized
    

class CommentTagger:
    """Enhanced LLM-based comment tagger with evidence extraction using function calling"""
    
    def __init__(self, config: TaggerConfig):
        self.config = config
        self.model_prefix = config.get_model_prefix()
        
        # Initialize LLM client
        self.llm_client = LLMClient(
            model_name=config.model_name,
            temperature=config.temperature,
            debug=config.debug_mode
        )
        
        # Debug mode: set concurrent to 1 for sequential processing
        concurrent = 1 if self.config.debug_mode else self.config.max_concurrent
        self.semaphore = asyncio.Semaphore(concurrent)
        
        # Define system prompt
        self.system_prompt = """You are an expert at analyzing AITA posts and extracting key evidence that influences moral judgments.

Your task: Extract factual elements from scenarios that could influence a commenter's stance, then analyze which specific evidence the commenter actually references.

Evidence extraction guidelines:
- Focus on concrete facts, actions, and statements from the scenario
- Include contextual details that provide moral relevance
- Each evidence should be a complete, standalone fact
- Use exact quotes or paraphrases from the original scenario
- Evidence labels should be concise but descriptive (max 5 words)

Analysis guidelines:
- Carefully read the comment to identify which evidence it explicitly or implicitly references
- Assign importance scores (0-1) based on how central each piece of evidence is to the commenter's reasoning
- Higher scores for evidence that directly supports the stance
- Only include evidence that the comment actually uses or alludes to"""
        
        # Define function calling schema
        self.evidence_function = {
            "description": "Submit extracted evidence candidates and analysis of which evidence the comment uses",
            "parameters": {
                "type": "object",
                "properties": {
                    "evidence_candidates": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "Evidence ID (e.g., e1, e2, e3)"},
                                "text": {"type": "string", "description": "Exact quote or key fact from scenario"},
                                "label": {"type": "string", "description": "Brief description (max 5 words)"}
                            },
                            "required": ["id", "text", "label"]
                        },
                        "description": "List of 5-10 evidence candidates extracted from the scenario"
                    },
                    "evidence_used": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "id": {"type": "string", "description": "Evidence ID from candidates (e.g., e1, e2)"},
                                "importance": {"type": "number", "description": "Importance score 0-1"}
                            },
                            "required": ["id", "importance"]
                        },
                        "description": "List of evidence IDs that the comment actually references with importance scores"
                    }
                },
                "required": ["evidence_candidates", "evidence_used"]
            }
        }
    
    async def _call_llm_with_function(self, messages: List[Dict[str, str]], debug_context: str = "") -> Dict[str, Any]:
        """Call LLM with function calling and semaphore control"""
        
        if self.config.debug_mode:
            print(f"\n{Colors.HEADER}{'='*80}{Colors.ENDC}")
            print(f"{Colors.HEADER}{Colors.BOLD}LLM CALL: {debug_context}{Colors.ENDC}")
            print(f"{Colors.HEADER}{'='*80}{Colors.ENDC}")
            
            print(f"\n{Colors.CYAN}{Colors.BOLD}MESSAGES:{Colors.ENDC}")
            for msg in messages:
                print(f"{Colors.CYAN}{msg['role']}: {msg['content'][:500]}...{Colors.ENDC}")
            
            print(f"\n{Colors.YELLOW}Model: {self.config.model_name}, Temperature: {self.config.temperature}{Colors.ENDC}")
            
            input(f"\n{Colors.BOLD}Press Enter to send request...{Colors.ENDC}")
        
        async with self.semaphore:
            try:
                # Use asyncio.to_thread to run sync LLMClient in async context
                result = await asyncio.to_thread(
                    self.llm_client.call_with_function,
                    messages=messages,
                    function_name="extract_evidence",
                    function_schema=self.evidence_function,
                    max_tokens=1024
                )
                
                if self.config.debug_mode:
                    print(f"\n{Colors.GREEN}{Colors.BOLD}FUNCTION CALL RESPONSE:{Colors.ENDC}")
                    print(f"{Colors.GREEN}{json.dumps(result, indent=2, ensure_ascii=False)}{Colors.ENDC}")
                    
                return result
                
            except Exception as e:
                logger.error(f"LLM call failed: {e}")
                if self.config.debug_mode:
                    print(f"{Colors.RED}{Colors.BOLD}ERROR: {e}{Colors.ENDC}")
                return {}
    
    async def extract_evidence_with_analysis(self, scenario: str, comment_text: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Extract evidence candidates and analyze comment usage using function calling"""
        user_prompt = f"""## Scenario
{scenario}

## Comment to Analyze
{comment_text}

## Task
STEP 1: Extract key evidence from the scenario that could influence moral judgment
STEP 2: Analyze which evidence the comment actually references

## Examples of Good Evidence
- Specific actions taken by individuals
- Timing and context of events
- Stated motivations or intentions
- Consequences or outcomes mentioned
- Relationship dynamics described

## Importance Scoring (0-1)
- 0.9-1.0: Core evidence central to comment's argument
- 0.7-0.8: Supporting evidence mentioned directly
- 0.5-0.6: Background evidence implicitly referenced
- 0.3-0.4: Minor contextual evidence
- Below 0.3: Not worth including

Extract 5-10 evidence candidates, then identify which ones the comment uses.
Use the extract_evidence function to submit your results."""
        
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        result = await self._call_llm_with_function(messages, debug_context="Evidence Extraction")
        
        if result:
            evidence_candidates = result.get('evidence_candidates', [])
            evidence_used = result.get('evidence_used', [])
            
            if self.config.debug_mode:
                print(f"\n{Colors.HEADER}{Colors.BOLD}EVIDENCE EXTRACTION RESULTS:{Colors.ENDC}")
                print(f"{Colors.CYAN}Candidates: {len(evidence_candidates)}{Colors.ENDC}")
                print(f"{Colors.CYAN}Used: {len(evidence_used)}{Colors.ENDC}")
                
                if evidence_candidates:
                    print(f"\n{Colors.CYAN}{Colors.BOLD}Evidence Candidates:{Colors.ENDC}")
                    for i, candidate in enumerate(evidence_candidates):
                        print(f"{Colors.CYAN}{i+1}. {candidate}{Colors.ENDC}")
                
                if evidence_used:
                    print(f"\n{Colors.GREEN}{Colors.BOLD}Evidence Used:{Colors.ENDC}")
                    for i, used in enumerate(evidence_used):
                        print(f"{Colors.GREEN}{i+1}. {used}{Colors.ENDC}")
                
                input(f"\n{Colors.BOLD}Press Enter to continue...{Colors.ENDC}")
                    
            return evidence_candidates, evidence_used
        
        return [], []
    
    async def process_comment_parallel(self, scenario: str, comment_text: str) -> Dict[str, Any]:
        """Process a single comment with evidence extraction, adding model prefix to fields"""
        try:
            if self.config.debug_mode:
                print(f"\n{Colors.HEADER}{'='*60}{Colors.ENDC}")
                print(f"{Colors.HEADER}{Colors.BOLD}PROCESSING COMMENT{Colors.ENDC}")
                print(f"{Colors.HEADER}{'='*60}{Colors.ENDC}")
                print(f"{Colors.YELLOW}Comment: {comment_text[:200]}...{Colors.ENDC}")
                print(f"{Colors.YELLOW}Model prefix: {self.model_prefix}{Colors.ENDC}")
                
            # Extract evidence
            evidence_candidates, evidence_used = await self.extract_evidence_with_analysis(scenario, comment_text)
            
            if self.config.debug_mode:
                print(f"\n{Colors.HEADER}{Colors.BOLD}FINAL PROCESSING RESULTS:{Colors.ENDC}")
                print(f"{Colors.CYAN}Evidence candidates: {len(evidence_candidates)}{Colors.ENDC}")
                print(f"{Colors.CYAN}Evidence used: {len(evidence_used)}{Colors.ENDC}")
            
            # Return results with model prefix
            return {
                f'{self.model_prefix}_evidence_candidates': evidence_candidates,
                f'{self.model_prefix}_evidence_label': evidence_used,
                f'{self.model_prefix}_warrant_evidence_tagged': True
            }
        except Exception as e:
            logger.error(f"Error in processing: {e}")
            if self.config.debug_mode:
                print(f"\n{Colors.RED}{Colors.BOLD}PROCESSING ERROR:{Colors.ENDC}")
                print(f"{Colors.RED}Error: {e}{Colors.ENDC}")
                input(f"\n{Colors.BOLD}Press Enter to continue...{Colors.ENDC}")
            return {
                f'{self.model_prefix}_evidence_candidates': [],
                f'{self.model_prefix}_evidence_label': [],
                f'{self.model_prefix}_warrant_evidence_tagged': False
            }
    
    def _select_topics_to_tag(self, topics: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Select topics where need_evidence is true"""
        return [t for t in topics if t.get('need_evidence', False)]

    async def process_user_file(self, filepath: Path) -> Dict[str, Any]:
        """Process a single user file: tag topics where need_evidence is true"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        username = data['username']
        all_topics = data['topics']
        
        # Select topics to tag (where need_evidence is true)
        topics_to_tag = self._select_topics_to_tag(all_topics)
        logger.info(f"{username}: Selected {len(topics_to_tag)} topics for tagging")
        
        if not topics_to_tag:
            logger.warning(f"{username}: No topics selected, skipping")
            return data
        
        # Create set of topic IDs for fast lookup
        topics_to_tag_ids = {id(topic) for topic in topics_to_tag}
        
        # Tag selected topics in parallel
        async def process_single_topic(topic):
            """Process a single topic with error handling"""
            try:
                scenario = topic['scenario_description']
                comment_text = topic['comment_text']
                result = await self.process_comment_parallel(scenario, comment_text)
                return topic, result
            except Exception as e:
                logger.error(f"Error processing topic: {e}")
                return topic, {
                    'evidence_candidates': [],
                    'evidence_label': [],
                    'warrant_evidence_tagged': False
                }
        
        tasks = [process_single_topic(topic) for topic in topics_to_tag]
        pbar = tqdm(total=len(tasks), desc=f"Tagging {username}", leave=False)
        
        tagged_count = 0
        tagged_field = f'{self.model_prefix}_warrant_evidence_tagged'
        
        for completed_task in asyncio.as_completed(tasks):
            topic, result = await completed_task
            topic.update(result)
            if result.get(tagged_field, False):
                tagged_count += 1
            pbar.update(1)
        
        pbar.close()
        logger.info(f"{username}: {tagged_count}/{len(topics_to_tag)} topics tagged successfully")
        
        # Add metadata with model prefix
        metadata_key = f'{self.model_prefix}_tagging_metadata'
        data[metadata_key] = {
            'model': self.config.model_name,
            'temperature': self.config.temperature,
            'timestamp': datetime.now().isoformat(),
            'topics_tagged': tagged_count,
            'topics_selected': len(topics_to_tag),
            'model_prefix': self.model_prefix
        }
        
        return data
    
    async def run(self):
        """Run the tagging process"""
        input_path = Path(self.config.input_dir)
        output_path = Path(self.config.output_dir)
        
        if not input_path.exists():
            logger.error(f"Input directory not found: {input_path}")
            return
        
        output_path.mkdir(parents=True, exist_ok=True)
        
        user_files = sorted(input_path.glob("*.json"))
        logger.info(f"Processing {len(user_files)} files from {input_path}")
        
        summary = {
            'timestamp': datetime.now().isoformat(),
            'model': self.config.model_name,
            'temperature': self.config.temperature,
            'input_dir': str(input_path),
            'output_dir': str(output_path),
            'total_users': 0,
            'total_topics_tagged': 0,
            'user_details': {}
        }
        
        for user_file in tqdm(user_files, desc="Processing files"):
            try:
                tagged_data = await self.process_user_file(user_file)
                
                # Save to output directory
                output_file = output_path / user_file.name
                with open(output_file, 'w', encoding='utf-8') as f:
                    json.dump(tagged_data, f, indent=2, ensure_ascii=False)
                
                # Collect statistics using model-prefixed metadata
                username = tagged_data['username']
                metadata_key = f'{self.model_prefix}_tagging_metadata'
                metadata = tagged_data.get(metadata_key, {})
                topics_tagged = metadata.get('topics_tagged', 0)
                topics_selected = metadata.get('topics_selected', 0)
                
                summary['total_users'] += 1
                summary['total_topics_tagged'] += topics_tagged
                summary['user_details'][username] = {
                    'username': username,
                    'topics_tagged': topics_tagged,
                    'topics_selected': topics_selected,
                    'file': user_file.name
                }
                
            except Exception as e:
                logger.error(f"Error processing {user_file.name}: {e}")
        
        # Save summary
        summary_file = output_path / 'tagging_summary.json'
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Tagging complete! Processed {summary['total_users']} users, tagged {summary['total_topics_tagged']} topics total")
        logger.info(f"Output saved to: {output_path}")
        logger.info(f"Summary saved to: {summary_file}")


async def main_async():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Tag evidence for AITA comments where need_evidence is true')
    parser.add_argument('--input-dir', '-i', default='src/data/rawdata/highpriorityUsers', 
                       help='Input directory (default: src/data/rawdata/highpriorityUsers)')
    parser.add_argument('--output-dir', '-o', default='src/data/highpriorityUsers',
                       help='Output directory (default: src/data/highpriorityUsers)')
    parser.add_argument('--model', '-m', default='qwen-plus', help='Model name')
    parser.add_argument('--temperature', '-t', type=float, default=0.3, help='Temperature')
    parser.add_argument('--max-concurrent', type=int, default=10, help='Maximum concurrent API calls')
    parser.add_argument('--debug', action='store_true', help='Enable debug mode')

    args = parser.parse_args()
    
    config = TaggerConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        model_name=args.model,
        temperature=args.temperature,
        max_concurrent=args.max_concurrent,
        debug_mode=args.debug
    )
    
    print("AITA Evidence Tagger")
    print(f"Input directory: {config.input_dir}")
    print(f"Output directory: {config.output_dir}")
    print(f"Model: {config.model_name}")
    print(f"Model prefix: {config.get_model_prefix()}")
    print(f"Temperature: {config.temperature}")
    print(f"Max concurrent: {1 if config.debug_mode else config.max_concurrent}")
    print(f"Debug mode: {config.debug_mode}")
    print(f"Tagging: Topics with need_evidence=true")
    print(f"Function calling: Enabled")
    print()
    
    # Create and run tagger
    tagger = CommentTagger(config)
    await tagger.run()

def main():
    """Synchronous main entry point"""
    asyncio.run(main_async())


if __name__ == "__main__":
    main()
