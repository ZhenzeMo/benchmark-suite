import os
import json
import asyncio
import logging
from pathlib import Path
from typing import Dict, List
from datetime import datetime

try:
    from src.utils.llm_utils import LLMClient
    OPENAI_AVAILABLE = True
except ImportError:
    OPENAI_AVAILABLE = False
    print("Warning: LLM utilities not available. Install with: pip install openai python-dotenv")

class EvidenceVerifier:
    def __init__(self, debug=False, model="qwen-max", input_dir=None, output_dir=None):
        if not OPENAI_AVAILABLE:
            raise ImportError("LLM utilities required. Install with: pip install openai python-dotenv")
        
        self.model = model
        self.debug = debug
        self.model_prefix = self._get_model_prefix()
        
        # Set input and output directories
        self.input_dir = Path(input_dir) if input_dir else Path("src/data/tagged")
        self.output_dir = Path(output_dir) if output_dir else Path("src/data/verified")
        
        # Initialize LLM client
        self.llm_client = LLMClient(model, temperature=0.1, debug=debug)
        
        # Setup logging
        self.setup_logging()
        
        # Define ANSI color codes for debug output
        self.colors = {
            'RESET': '\033[0m',
            'BOLD': '\033[1m',
            'RED': '\033[31m',
            'GREEN': '\033[32m',
            'YELLOW': '\033[33m',
            'BLUE': '\033[34m',
            'MAGENTA': '\033[35m',
            'CYAN': '\033[36m',
            'WHITE': '\033[37m'
        }
        
        # Initialize function calling schema
        self._init_function_schema()
        
        # Statistics tracking
        self.stats = {
            "total_processed": 0,
            "ranking_consistent": 0,
            "ranking_inconsistent": 0
        }
    
    def _get_model_prefix(self) -> str:
        """Get normalized model prefix for field naming"""
        return self.model.lower().replace('-', '').replace('/', '_').replace('.', '')
    
    def is_llama_model(self) -> bool:
        """Check if using Llama model"""
        return "llama" in self.model.lower()
    
    def is_deepseek_model(self) -> bool:
        """Check if using DeepSeek model"""
        return "deepseek" in self.model.lower()
    
    def _init_function_schema(self):
        """Initialize function calling schema"""
        self.evidence_function = {
            "description": "Submit evidence verification result with re-ranking",
            "parameters": {
                "type": "object",
                "properties": {
                    "verdict": {
                        "type": "string",
                        "enum": ["PASS", "FAIL"],
                        "description": "Verification verdict"
                    },
                    "problems": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "type": {"type": "string"},
                                "id": {"type": "string"},
                                "scenario_quote": {"type": "string"},
                                "comment_quote": {"type": "string"},
                                "note": {"type": "string"}
                            },
                            "required": ["type", "note"]
                        }
                    },
                    "reranked_evidence_ids": {
                        "type": "array",
                        "items": {
                            "type": "string",
                            "description": "Must be from evidence_candidates"
                        },
                        "description": "All evidence IDs from candidates, ranked by comment emphasis. No duplicates. If fewer candidates exist, return all available."
                    }
                },
                "required": ["verdict", "problems", "reranked_evidence_ids"]
            }
        }

    def setup_logging(self):
        """Setup logging configuration"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.timestamp = timestamp
        
        # Create log directory if not exists
        log_dir = Path("log")
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"evidence_verifier_{timestamp}.log"
        
        # Setup logger
        self.logger = logging.getLogger(f"verifier_{timestamp}")
        self.logger.setLevel(logging.INFO)
        
        # Clear existing handlers
        self.logger.handlers.clear()
        
        # File handler
        file_handler = logging.FileHandler(log_file, encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        
        # Console handler (only in debug mode)
        if self.debug:
            console_handler = logging.StreamHandler()
            console_handler.setLevel(logging.INFO)
            self.logger.addHandler(console_handler)
        
        # Formatter
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        
        self.logger.addHandler(file_handler)
        self.logger.info(f"Evidence Verifier started - Debug: {self.debug}")

    def get_evidence_verification_prompt(self, scenario: str, comment_text: str, 
                                       evidence_candidates: List[Dict], 
                                       evidence_used: List[Dict]) -> List[Dict]:
        """Create prompt for evidence verification"""
        system_prompt = """You are a strict verifier.
Only use the provided Scenario and Comment. Do not use outside knowledge.
Evidence candidates must be factual and directly supported by the Scenario.
Evidence_used items must be explicitly mentioned or clearly implied by the Comment.
If any required support is missing, verdict must be "FAIL".
When failing, list the minimal set of problems.
Quotes must be exact substrings from the Scenario/Comment, otherwise write "NOT_FOUND".
Use the submit_evidence_verification function to provide your structured response."""

        user_prompt = f"""## Scenario

{scenario}

## Comment

{comment_text}

## Evidence candidates (step-1)

{json.dumps(evidence_candidates, indent=2)}

## Evidence used (step-1)

{json.dumps(evidence_used, indent=2)}

## Task

1) Verify whether the evidence extraction is acceptable.

Acceptance criteria:
A) Every evidence_candidate is directly supported by the Scenario as a factual claim (no speculation, no moral judgment).
B) Every evidence_used id refers to an evidence_candidate AND is supported by the Comment (explicitly or clearly implied).

2) Re-rank ALL evidence candidates based on how strongly they are emphasized in the Comment.
Rank by actual importance in the comment text, not by previous importance ratings.
Return ALL evidence candidate IDs in order of importance (most important first).
MUST use only IDs that exist in evidence_candidates. No duplicates.

Use the submit_evidence_verification function with:
- verdict: "PASS" or "FAIL"
- problems: array of problem objects with type, id, quotes, and note
- reranked_evidence_ids: top 4 evidence IDs ranked by comment emphasis

Rules for quotes:
- For candidate problems: scenario_quote must be an exact quote that should support it; if none exists, "NOT_FOUND".
- For used problems: comment_quote must be an exact quote that should support it; if none exists, "NOT_FOUND"."""

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]


    async def verify_evidence(self, scenario: str, comment_text: str,
                            evidence_candidates: List[Dict],
                            evidence_used: List[Dict]) -> Dict:
        """Verify evidence extraction using LLM with function calling"""
        try:
            messages = self.get_evidence_verification_prompt(
                scenario, comment_text, evidence_candidates, evidence_used
            )
            
            if self.debug:
                print(f"\n{self.colors['CYAN']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['CYAN']}EVIDENCE VERIFICATION REQUEST{self.colors['RESET']}")
                print(f"{self.colors['CYAN']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Scenario: {scenario[:200]}...{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Comment: {comment_text[:200]}...{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Evidence candidates: {len(evidence_candidates)}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Evidence used: {len(evidence_used)}{self.colors['RESET']}")
                print(f"{self.colors['CYAN']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['YELLOW']}Full prompt:{self.colors['RESET']}")
                for msg in messages:
                    print(f"{self.colors['WHITE']}{msg['role']}: {msg['content'][:500]}...{self.colors['RESET']}")
                print(f"{self.colors['CYAN']}{'='*80}{self.colors['RESET']}")
                input(f"{self.colors['YELLOW']}Press Enter to send evidence verification request...{self.colors['RESET']}")
            
            # Call LLM with function calling
            result = await asyncio.to_thread(
                self.llm_client.call_with_function,
                messages=messages,
                function_name="submit_evidence_verification",
                function_schema=self.evidence_function
            )
            
            # Handle empty or malformed result
            if not result:
                self.logger.error("Empty result from LLM function call")
                result = {
                    "verdict": "FAIL",
                    "problems": [{"type": "API_ERROR", "note": "Empty response from LLM"}],
                    "reranked_evidence_ids": []
                }
            
            # Ensure result has required fields
            if "verdict" not in result:
                result["verdict"] = "FAIL"
            if "problems" not in result:
                result["problems"] = []
            if "reranked_evidence_ids" not in result:
                result["reranked_evidence_ids"] = []
            
            # Validate reranked IDs exist in candidates
            candidate_ids = {c["id"] for c in evidence_candidates}
            reranked_ids = result.get("reranked_evidence_ids", [])
            valid_ids = [eid for eid in reranked_ids if eid in candidate_ids]
            result["reranked_evidence_ids"] = valid_ids
            
            # Compare ranking consistency and add metadata (before debug output)
            original_ranking = self.get_original_evidence_ranking(evidence_used)
            new_ranking = result.get("reranked_evidence_ids", [])
            
            ranking_consistent = False
            if original_ranking and new_ranking:
                ranking_consistent = original_ranking[0] == new_ranking[0]
                if ranking_consistent:
                    self.stats["ranking_consistent"] += 1
                else:
                    self.stats["ranking_inconsistent"] += 1
            
            # Add detailed metadata to result
            result["verification_metadata"] = {
                "original_ranking": original_ranking,
                "new_ranking": new_ranking,
                "ranking_consistent": ranking_consistent,
                "top_item_changed": not ranking_consistent if original_ranking and new_ranking else None,
                "num_problems": len(result.get("problems", [])),
                "problem_types": [p.get("type") for p in result.get("problems", [])],
                "candidate_count": len(evidence_candidates),
                "used_count": len(evidence_used)
            }
            
            if self.debug:
                print(f"\n{self.colors['GREEN']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['GREEN']}EVIDENCE VERIFICATION RESPONSE{self.colors['RESET']}")
                print(f"{self.colors['GREEN']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Verdict: {self.colors['CYAN']}{result.get('verdict')}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Problems: {len(result.get('problems', []))}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Original ranking: {original_ranking}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}New ranking: {new_ranking}{self.colors['RESET']}")
                if result.get('problems'):
                    print(f"{self.colors['RED']}Problems found:{self.colors['RESET']}")
                    for problem in result['problems']:
                        print(f"  {self.colors['RED']}- {problem.get('type')}: {problem.get('note')}{self.colors['RESET']}")
                
                # Show metadata (now available)
                metadata = result.get("verification_metadata", {})
                print(f"{self.colors['CYAN']}Saving to JSON:{self.colors['RESET']}")
                print(f"  {self.colors['WHITE']}- Ranking consistent: {metadata.get('ranking_consistent')}{self.colors['RESET']}")
                print(f"  {self.colors['WHITE']}- Problems count: {metadata.get('num_problems')}{self.colors['RESET']}")
                print(f"  {self.colors['WHITE']}- Problem types: {metadata.get('problem_types')}{self.colors['RESET']}")
                if not ranking_consistent:
                    print(f"  {self.colors['YELLOW']}- Note: Ranking changed (original top: {original_ranking[0] if original_ranking else 'N/A'}, new top: {new_ranking[0] if new_ranking else 'N/A'}){self.colors['RESET']}")
                print(f"{self.colors['GREEN']}{'='*80}{self.colors['RESET']}")
                input(f"{self.colors['YELLOW']}Press Enter to continue...{self.colors['RESET']}")
            
            return result
            
        except Exception as e:
            error_msg = f"Error in evidence verification: {e}"
            self.logger.error(error_msg)
            if self.debug:
                print(f"{self.colors['RED']}{error_msg}{self.colors['RESET']}")
            return {"verdict": "FAIL", "problems": [{"type": "API_ERROR", "note": str(e)}], "reranked_evidence_ids": []}


    def get_original_evidence_ranking(self, evidence_used: List[Dict]) -> List[str]:
        """Get original evidence ranking based on importance ratings"""
        if not evidence_used:
            return []
        
        # Sort by importance (higher first) and return IDs
        ranked = sorted(evidence_used, key=lambda x: x.get("importance", 0), reverse=True)
        return [item["id"] for item in ranked]


    def _find_evidence_fields(self, topic: Dict) -> tuple:
        """Find evidence fields with model prefix in topic"""
        # Look for evidence_candidates and evidence_label with any prefix
        candidates_key = None
        label_key = None
        
        for key in topic.keys():
            if key.endswith("_evidence_candidates"):
                candidates_key = key
            elif key.endswith("_evidence_label"):
                label_key = key
        
        # Fallback to no prefix
        if not candidates_key:
            candidates_key = "evidence_candidates"
        if not label_key:
            label_key = "evidence_label"
        
        return candidates_key, label_key
    
    async def process_single_topic(self, topic: Dict, source_model_prefix: str = None) -> Dict:
        """Process a single topic and return verification results only"""
        try:
            scenario = topic.get("scenario_description", "")
            comment_text = topic.get("comment_text", "")
            
            # Find evidence fields dynamically
            candidates_key, label_key = self._find_evidence_fields(topic)
            evidence_candidates = topic.get(candidates_key, [])
            evidence_used = topic.get(label_key, [])
            
            if self.debug:
                print(f"\n{self.colors['BLUE']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['BLUE']}PROCESSING TOPIC{self.colors['RESET']}")
                print(f"{self.colors['BLUE']}{'='*80}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Post ID: {topic.get('post_id')}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Comment ID: {topic.get('comment_id')}{self.colors['RESET']}")
                print(f"{self.colors['WHITE']}Evidence candidates: {len(evidence_candidates)}{self.colors['RESET']}")
                print(f"{self.colors['BLUE']}{'='*80}{self.colors['RESET']}")
                input(f"{self.colors['YELLOW']}Press Enter to start verification...{self.colors['RESET']}")
            
            # Perform evidence verification
            verify_result = await self.verify_evidence(
                scenario, comment_text, evidence_candidates, evidence_used
            )
            
            # Extract metadata
            metadata = verify_result.get("verification_metadata", {})
            original_ranking = metadata.get("original_ranking", [])
            new_ranking = metadata.get("new_ranking", [])
            
            # Build compact verification result
            verification = {
                "post_id": topic.get("post_id"),
                "comment_id": topic.get("comment_id"),
                "verdict": verify_result.get("verdict"),
                "problems": verify_result.get("problems", []),
                "reranked_evidence_ids": verify_result.get("reranked_evidence_ids", []),
                "ranking_changed": metadata.get("top_item_changed", False),
                "original_top": original_ranking[0] if original_ranking else None,
                "new_top": new_ranking[0] if new_ranking else None
            }
            
            self.stats["total_processed"] += 1
            return verification
            
        except Exception as e:
            error_msg = f"Error processing topic {topic.get('post_id', 'unknown')}: {e}"
            self.logger.error(error_msg)
            if self.debug:
                print(f"{self.colors['RED']}{error_msg}{self.colors['RESET']}")
            
            return {
                "post_id": topic.get("post_id"),
                "comment_id": topic.get("comment_id"),
                "error": str(e),
                "error_type": type(e).__name__
            }

    def _detect_source_model_prefix(self, topics: List[Dict]) -> str:
        """Detect source model prefix from topics with evidence data"""
        for topic in topics:
            for key in topic.keys():
                if key.endswith("_evidence_candidates"):
                    # Extract prefix before _evidence_candidates
                    prefix = key.replace("_evidence_candidates", "")
                    return prefix
        return "unknown"
    
    async def process_file(self, input_file: Path) -> None:
        """Process a single JSON file and save verification results"""
        self.logger.info(f"Processing file: {input_file.stem}")
        print(f"Processing {input_file.stem}...")
        
        # Load input JSON data
        with open(input_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        topics = data.get("topics", [])
        
        # Detect source model prefix from evidence fields
        source_model_prefix = self._detect_source_model_prefix(topics)
        
        verifications = []
        
        # Process each topic
        for topic in topics:
            # Only verify topics where need_evidence is true
            if not topic.get("need_evidence", False):
                continue
            
            # Check if topic has evidence data (with any prefix)
            candidates_key, label_key = self._find_evidence_fields(topic)
            if candidates_key in topic and label_key in topic:
                verification = await self.process_single_topic(topic, source_model_prefix)
                verifications.append(verification)
        
        # Build verification key: verifier_verify_source
        # e.g., "qwenmax_verify_metallama_llama3370binstruct"
        verify_key = f"{self.model_prefix}_verify_{source_model_prefix}"
        
        # Build compact output - only verification results
        output_data = {
            verify_key: verifications
        }
        
        # Create output directory if needed
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save to output file
        output_file = self.output_dir / input_file.name
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(output_data, f, indent=2, ensure_ascii=False)
        
        need_evidence_count = sum(1 for t in topics if t.get("need_evidence", False))
        self.logger.info(f"Total topics: {len(topics)}, Need evidence: {need_evidence_count}, Verified: {len(verifications)}")
        self.logger.info(f"Saved {len(verifications)} verification results to {output_file}")
        self.logger.info(f"Verification key: {verify_key}")

    async def run_verification(self) -> None:
        """Main function to run verification on all files"""
        if not self.input_dir.exists():
            self.logger.error(f"Input directory not found: {self.input_dir}")
            print(f"Error: Input directory not found: {self.input_dir}")
            return
        
        # Get all JSON files from input directory
        json_files = list(self.input_dir.glob("*.json"))
        
        if not json_files:
            self.logger.warning(f"No JSON files found in {self.input_dir}")
            print(f"No JSON files found in {self.input_dir}")
            return
        
        self.logger.info(f"Found {len(json_files)} files to process")
        print(f"\nInput directory: {self.input_dir}")
        print(f"Output directory: {self.output_dir}")
        print(f"Model: {self.model} (prefix: {self.model_prefix})")
        print(f"Found {len(json_files)} files to process\n")
        
        if self.debug:
            # Debug mode: process files sequentially
            for json_file in json_files:
                print(f"\n{self.colors['MAGENTA']}{'='*60}{self.colors['RESET']}")
                print(f"{self.colors['MAGENTA']}PROCESSING FILE: {json_file.stem}{self.colors['RESET']}")
                print(f"{self.colors['MAGENTA']}{'='*60}{self.colors['RESET']}")
                await self.process_file(json_file)
        else:
            # Process files concurrently with batch limit
            async def process_batch(batch):
                tasks = [self.process_file(f) for f in batch]
                await asyncio.gather(*tasks)
            
            batch_size = 5
            for i in range(0, len(json_files), batch_size):
                batch = json_files[i:i + batch_size]
                await process_batch(batch)
                print(f"Progress: {min(i + batch_size, len(json_files))}/{len(json_files)} files")
        
        # Print final statistics
        print("\n=== Verification Statistics ===")
        print(f"Total topics processed: {self.stats['total_processed']}")
        
        total_ranking = self.stats['ranking_consistent'] + self.stats['ranking_inconsistent']
        
        if total_ranking > 0:
            print(f"Ranking consistent (top 1 unchanged): {self.stats['ranking_consistent']}")
            print(f"Ranking inconsistent (top 1 changed): {self.stats['ranking_inconsistent']}")
            consistency_rate = (self.stats['ranking_consistent'] / total_ranking) * 100
            print(f"Pass rate (top 1 consistency): {consistency_rate:.1f}%")
        
        print(f"\nResults saved to: {self.output_dir}")

async def main(debug=False, model="qwen-max", input_dir=None, output_dir=None):
    if not OPENAI_AVAILABLE:
        print("Error: LLM utilities required. Install with: pip install openai python-dotenv")
        return
    
    verifier = EvidenceVerifier(
        debug=debug, 
        model=model,
        input_dir=input_dir,
        output_dir=output_dir
    )
    await verifier.run_verification()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(
        description='Evidence Verification Tool - Verifies evidence extraction and re-ranks evidence by importance.',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python evidenceCheck.py -m qwen-max -i src/data/tagged/llama
  python evidenceCheck.py --debug -m qwen-plus -i src/data/tagged/llama
  python evidenceCheck.py -m deepseek-chat -i src/data/tagged/qwen-plus -o verified

Supported models:
  qwen-max, qwen-plus, qwen-flash    - Qwen models (QWEN_API_KEY)
  deepseek-chat, deepseek-reasoner   - DeepSeek models (QWEN_API_KEY)
  meta-llama/llama-3.3-70b-instruct  - Llama models (LLAMA_API_KEY)
        """
    )
    
    parser.add_argument('--model', '-m', default='qwen-max',
                       help='Model name (default: qwen-max)')
    parser.add_argument('--input-dir', '-i', default='src/data/tagged',
                       help='Input directory (default: src/data/tagged)')
    parser.add_argument('--output-dir', '-o', default='src/data/verified',
                       help='Output directory (default: src/data/verified)')
    parser.add_argument('--debug', action='store_true',
                       help='Enable debug mode (interactive, step-by-step)')
    
    args = parser.parse_args()
    
    # Run verification
    asyncio.run(main(
        debug=args.debug,
        model=args.model,
        input_dir=args.input_dir,
        output_dir=args.output_dir
    ))