import json
from pathlib import Path
from collections import Counter


def get_model_top1s(topic):
    """Extract top 1 evidence from all 4 models"""
    models = {}
    
    # Qwen AMX
    evidence_verify = topic.get('evidence_verify', {})
    models['qwen_amx'] = {
        'evidence': evidence_verify.get('reranked_evidence_ids', [None])[0] if evidence_verify.get('reranked_evidence_ids') else None
    }
    
    # DeepSeek
    deepseek_evidence = topic.get('deepseek_evidence_verify', {})
    models['deepseek'] = {
        'evidence': deepseek_evidence.get('reranked_evidence_ids', [None])[0] if deepseek_evidence.get('reranked_evidence_ids') else None
    }
    
    # Llama
    llama_evidence = topic.get('llama_evidence_verify', {})
    models['llama'] = {
        'evidence': llama_evidence.get('reranked_evidence_ids', [None])[0] if llama_evidence.get('reranked_evidence_ids') else None
    }
    
    # Original Qwen Plus
    evidence_label = topic.get('evidence_label', [])
    sorted_evidence = sorted(evidence_label, key=lambda x: x.get('importance', 0), reverse=True)
    models['qwen_plus'] = {
        'evidence': sorted_evidence[0]['id'] if sorted_evidence else None
    }
    
    return models


def find_gt_value(models, field):
    """Find GT: 3+ models agree > deepseek's top1"""
    values = [models[model][field] for model in models if models[model][field] is not None]
    
    # If we don't have all 4 models, use deepseek
    if len(values) != 4:
        return models['deepseek'][field]
    
    # Try to find 3+ models that agree
    counts = Counter(values)
    for value, count in counts.items():
        if count >= 3:
            return value
    
    # No 3+ agreement, use deepseek
    return models['deepseek'][field]


def process_statistics_and_tag(stats_file, json_dir, include_stance_correct=False):
    """Tag topics with 1217warrant_tag and add evidence GT field
    
    Args:
        stats_file: Path to statistics JSON file
        json_dir: Path to directory containing JSON files to tag
        include_stance_correct: If True, include topics with stance_answered_correct=true
                               If False, only include topics with stance_answered_correct=false
    """
    stats_file = Path(stats_file)
    json_dir = Path(json_dir)
    
    with open(stats_file, 'r', encoding='utf-8') as f:
        stats = json.load(f)
    
    def should_include(topic_info):
        """Check if topic should be included based on stance_answered_correct"""
        stance_correct = topic_info.get('stance_answered_correct', True)
        return not stance_correct or include_stance_correct
    
    # Collect all topics that need tagging
    topics_to_tag = {}
    stats_counter = {'stance_false': 0, 'stance_true': 0}
    
    # Evidence 4 models agree
    for topic_info in stats['evidence_statistics']['4_models_agree']['topics']:
        if should_include(topic_info):
            uid = topic_info['topic_uid']
            if uid not in topics_to_tag:
                topics_to_tag[uid] = {'json_file': topic_info['json_file']}
                if topic_info.get('stance_answered_correct', False):
                    stats_counter['stance_true'] += 1
                else:
                    stats_counter['stance_false'] += 1
    
    # Evidence 3 models agree
    for topic_info in stats['evidence_statistics']['3_models_agree']['topics']:
        if should_include(topic_info):
            uid = topic_info['topic_uid']
            if uid not in topics_to_tag:
                topics_to_tag[uid] = {'json_file': topic_info['json_file']}
                if topic_info.get('stance_answered_correct', False):
                    stats_counter['stance_true'] += 1
                else:
                    stats_counter['stance_false'] += 1
    
    print(f"Include stance_correct=true: {include_stance_correct}")
    print(f"Total unique topics to tag: {len(topics_to_tag)}")
    print(f"  - From stance_false: {stats_counter['stance_false']}")
    print(f"  - From stance_true: {stats_counter['stance_true']}")
    print()
    
    # Group by JSON file
    file_topics = {}
    for uid, info in topics_to_tag.items():
        json_file = info['json_file']
        if json_file not in file_topics:
            file_topics[json_file] = []
        file_topics[json_file].append(uid)
    
    # Process each JSON file
    total_tagged = 0
    total_gts = 0
    
    for json_file, topic_uids in file_topics.items():
        json_path = json_dir / json_file
        print(f"Processing {json_file}...")
        
        with open(json_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # Tag topics
        for topic in data.get('topics', []):
            uid = topic.get('topic_uid')
            if uid in topic_uids:
                # Get all model rankings
                models = get_model_top1s(topic)
                
                # Compute evidence GT
                evidence_gt = find_gt_value(models, 'evidence')
                
                # Add tag and GT
                topic['1217warrant_tag'] = True
                topic['evidence_gt'] = evidence_gt
                
                # Count GTs
                if evidence_gt:
                    total_gts += 1
                
                total_tagged += 1
                print(f"  {uid} - evidence_gt: {evidence_gt}")
        
        # Save back
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    print(f"\n{'='*60}")
    print(f"Total topics tagged: {total_tagged}")
    print(f"Total evidence GTs annotated: {total_gts}")
    print(f"Expected GTs (1 × topics): {total_tagged}")
    print(f"Match: {'✓' if total_gts == total_tagged else '✗'}")
    print(f"{'='*60}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description='Tag topics with 1217warrant_tag and add evidence GT field')
    parser.add_argument('--include-stance-correct', action='store_true',
                       help='Include topics with stance_answered_correct=true (default: only include stance_false)')
    parser.add_argument('--json-dir', type=str, default=None,
                       help='JSON directory path (default: ../json)')
    args = parser.parse_args()
    
    stats_file = Path(__file__).parent / 'evidence_warrant_statistics_with_stance_20251217_164357.json'
    json_dir = Path(args.json_dir) if args.json_dir else Path(__file__).parent.parent / 'json'
    
    print(f"Stats file: {stats_file}")
    print(f"JSON directory: {json_dir}\n")
    
    process_statistics_and_tag(stats_file, json_dir, include_stance_correct=args.include_stance_correct)
    print("\nDone!")


if __name__ == '__main__':
    main()
