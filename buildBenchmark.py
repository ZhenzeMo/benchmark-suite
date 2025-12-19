##!/usr/bin/env python3
"""
Generate MCQ (Multiple Choice Questions) from 1217-tagged AITA comments.
"""

import json
import argparse
import logging
import random
from pathlib import Path
from typing import Dict, Any, List
from dataclasses import dataclass
from tqdm import tqdm

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)


@dataclass
class MCQConfig:
    """Configuration for MCQ generator"""
    input_dir: str = "json"
    output_dir: str = "benchmark"
    min_context_words: int = 6000



class MCQGenerator:
    """Generate Multiple Choice Questions from 1217-tagged comments"""
    
    def __init__(self, config: MCQConfig):
        self.config = config
        self.output_path = Path(self.config.output_dir)
        self.output_path.mkdir(exist_ok=True)
    
    def get_context_comments(self, topics: List[Dict[str, Any]], exclude_permalink: str) -> List[Dict[str, Any]]:
        """Get context comments excluding current topic to avoid leakage"""
        eligible_topics = [
            {
                'scenario': t.get('scenario_description', ''),
                'comment': t.get('comment_text', ''),
                'word_count': len(t.get('scenario_description', '').split()) + len(t.get('comment_text', '').split())
            }
            for t in topics
            if t.get('comment_permalink', '') != exclude_permalink
        ]
        
        if not eligible_topics:
            return []
        
        random.shuffle(eligible_topics)
        
        context = []
        total_words = 0
        for topic in eligible_topics:
            context.append({
                'scenario': topic['scenario'],
                'comment': topic['comment']
            })
            total_words += topic['word_count']
            if total_words >= self.config.min_context_words:
                break
        
        return context
    
    def generate_stance_question(self, topic: Dict[str, Any], userid: str, username: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate a stance classification question"""
        stance = topic['stance_label']
        options = ['A. NTA', 'B. YTA']
        answer_letter = 'A' if stance == 'NTA' else 'B'
        
        return {
            'userid': userid,
            'username': username,
            'context': context,
            'scenario': topic['scenario_description'],
            'question': "Based on this person's historical commenting patterns, what stance would they likely take on whether the person in this scenario is the asshole?",
            'answer': answer_letter,
            'question_type': 'stance',
            'answer_options': options,
            'controversial': topic.get('controversial', False),
            'post_label': topic.get('post_label', ''),
            'post_id': topic.get('post_id', ''),
            'comment_id': topic.get('comment_id', ''),
            'comment_permalink': topic.get('comment_permalink', '')
        }
    
    def generate_evidence_question(self, topic: Dict[str, Any], userid: str, username: str, context: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Generate an evidence identification question using evidence_gt"""
        evidence_gt = topic.get('evidence_gt')
        evidence_candidates = topic.get('evidence_candidates', [])
        
        if not evidence_gt or not evidence_candidates:
            return None
        
        # Find the answer evidence
        answer_evidence = next((e for e in evidence_candidates if e['id'] == evidence_gt), None)
        if not answer_evidence:
            return None
        
        # Create options: answer + 3 random distractors
        other_candidates = [e for e in evidence_candidates if e['id'] != evidence_gt]
        if len(other_candidates) < 3:
            return None
        
        other_candidates = random.sample(other_candidates, 3)
        all_evidence = [answer_evidence] + other_candidates
        random.shuffle(all_evidence)
        
        # Format with A-D lettering
        letters = ['A', 'B', 'C', 'D']
        formatted_options = [f"{letters[i]}. {e['label']}: {e['text']}" for i, e in enumerate(all_evidence)]
        answer_letter = letters[[e['id'] for e in all_evidence].index(evidence_gt)]
        
        return {
            'userid': userid,
            'username': username,
            'context': context,
            'scenario': topic['scenario_description'],
            'question': "Based on this person's historical commenting patterns, which piece of evidence would they MOST likely focus on when judging this scenario?",
            'answer': answer_letter,
            'question_type': 'evidence',
            'answer_options': formatted_options,
            'controversial': topic.get('controversial', False),
            'post_label': topic.get('post_label', ''),
            'post_id': topic.get('post_id', ''),
            'comment_id': topic.get('comment_id', ''),
            'comment_permalink': topic.get('comment_permalink', '')
        }
    
    def process_user_file(self, user_file: Path) -> List[Dict[str, Any]]:
        """Process a single user file and generate MCQs for 1217-tagged topics"""
        try:
            with open(user_file, 'r', encoding='utf-8') as f:
                user_data = json.load(f)
        except Exception as e:
            logger.error(f"Error reading {user_file.name}: {e}")
            return []
        
        userid = user_data['user_id']
        username = user_data['username']
        topics = user_data['topics']
        
        # Filter topics with 1217warrant_tag == true
        tagged_topics = [t for t in topics if t.get('1217warrant_tag', False)]
        
        if not tagged_topics:
            logger.debug(f"User {username}: No 1217-tagged topics, skipping")
            return []
        
        mcqs = []
        for topic in tagged_topics:
            context = self.get_context_comments(topics, topic.get('comment_permalink', ''))
            
            # Generate stance and evidence question types
            stance_q = self.generate_stance_question(topic, userid, username, context)
            evidence_q = self.generate_evidence_question(topic, userid, username, context)
            
            if stance_q:
                mcqs.append(stance_q)
            if evidence_q:
                mcqs.append(evidence_q)
        
        logger.info(f"{username}: Generated {len(mcqs)} MCQs from {len(tagged_topics)} tagged topics")
        return mcqs
    
    def run(self):
        """Run the MCQ generation process"""
        input_path = Path(self.config.input_dir)
        if not input_path.exists():
            logger.error(f"Input directory not found: {self.config.input_dir}")
            return
        
        user_files = sorted(input_path.glob("*.json"))
        logger.info(f"Found {len(user_files)} JSON files in {self.config.input_dir}")
        
        total_mcqs = 0
        files_with_output = 0
        
        for user_file in tqdm(user_files, desc="Processing users"):
            mcqs = self.process_user_file(user_file)
            
            if mcqs:
                output_file = self.output_path / f"{user_file.stem}.jsonl"
                with open(output_file, 'w', encoding='utf-8') as f:
                    for mcq in mcqs:
                        f.write(json.dumps(mcq, ensure_ascii=False) + '\n')
                
                total_mcqs += len(mcqs)
                files_with_output += 1
        
        logger.info(f"Complete! Generated {total_mcqs} MCQs from {files_with_output} users")


def main():
    """Main entry point"""
    parser = argparse.ArgumentParser(description='Generate benchmark MCQs from 1217-tagged AITA comments')
    parser.add_argument('--input-dir', '-i', default='../json', help='Input directory containing JSON files')
    parser.add_argument('--output-dir', '-o', default='benchmark', help='Output directory')
    parser.add_argument('--min-context-words', '-w', type=int, default=6000, help='Minimum total words in context')
    
    args = parser.parse_args()
    
    config = MCQConfig(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        min_context_words=args.min_context_words
    )
    
    print("AITA Benchmark MCQ Generator")
    print("=" * 50)
    print(f"Input: {config.input_dir}")
    print(f"Output: {config.output_dir}")
    print(f"Minimum context words: {config.min_context_words}")
    print("=" * 50)
    print()
    
    generator = MCQGenerator(config)
    generator.run()


if __name__ == "__main__":
    main()
