"""
Data Processing Module for MikanGPT

Handles CSV data processing and conversation format conversion.
Refactored with proper error handling, type hints, and CLI interface.
"""

import argparse
import csv
import logging
import os
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class ConversationDataProcessor:
    """
    Process Discord conversation data from CSV to training format.
    
    Features:
    - Flexible column selection
    - Merge consecutive messages from same speaker
    - Format for GPT-2 training
    - Support for filtering by speaker
    """
    
    # Column indices for standard Discord export format
    DEFAULT_COLUMNS = {
        'author': 0,
        'content': 1,
        'timestamp': 2,
        'attachments': 4,
        'reactions': 5
    }
    
    def __init__(
        self,
        data_file: str,
        output_file: str,
        speaker_column: int = 0,
        content_column: int = 1,
        skip_columns: Optional[List[int]] = None
    ):
        """
        Initialize processor.
        
        Args:
            data_file: Input CSV file path
            output_file: Output training data file path
            speaker_column: Column index for speaker name
            content_column: Column index for message content
            skip_columns: List of column indices to skip
        """
        self.data_file = Path(data_file)
        self.output_file = Path(output_file)
        self.speaker_column = speaker_column
        self.content_column = content_column
        self.skip_columns = skip_columns or [2, 4, 5]  # timestamp, attachments, reactions
    
    def load_raw_data(self) -> List[List[str]]:
        """
        Load raw data from CSV file.
        
        Returns:
            List of rows (excluding header)
            
        Raises:
            FileNotFoundError: If data file doesn't exist
            ValueError: If data file is empty
        """
        if not self.data_file.exists():
            raise FileNotFoundError(f"Data file not found: {self.data_file}")
        
        raw_data = []
        with open(self.data_file, 'r', encoding='utf-8') as f:
            reader = csv.reader(f)
            # Skip header row
            next(reader, None)
            for row in reader:
                if row:  # Skip empty rows
                    raw_data.append(row)
        
        if not raw_data:
            raise ValueError(f"No data found in {self.data_file}")
        
        logger.info(f"Loaded {len(raw_data)} rows from {self.data_file}")
        return raw_data
    
    def extract_conversations(self, raw_data: List[List[str]]) -> List[List[str]]:
        """
        Extract speaker-content pairs from raw data.
        
        Args:
            raw_data: List of rows from CSV
            
        Returns:
            List of [speaker, content] pairs
        """
        conversations = []
        
        for row in raw_data:
            # Skip if row doesn't have enough columns
            if len(row) <= max(self.speaker_column, self.content_column):
                continue
            
            speaker = row[self.speaker_column]
            content = row[self.content_column]
            
            # Skip empty content
            if content.strip():
                conversations.append([speaker, content])
        
        logger.info(f"Extracted {len(conversations)} conversations")
        return conversations
    
    def merge_consecutive_messages(
        self,
        conversations: List[List[str]]
    ) -> List[List[str]]:
        """
        Merge consecutive messages from the same speaker.
        
        Args:
            conversations: List of [speaker, content] pairs
            
        Returns:
            Merged conversations
        """
        if not conversations:
            return []
        
        merged = []
        current_speaker = None
        current_content = []
        
        for speaker, content in conversations:
            if speaker == current_speaker:
                # Same speaker, merge content
                current_content.append(content)
            else:
                # Different speaker, save previous and start new
                if current_speaker is not None:
                    merged.append([current_speaker, ' '.join(current_content)])
                current_speaker = speaker
                current_content = [content]
        
        # Don't forget the last speaker
        if current_speaker is not None:
            merged.append([current_speaker, ' '.join(current_content)])
        
        logger.info(f"Merged to {len(merged)} conversations")
        return merged
    
    def format_for_training(
        self,
        merged_conversations: List[List[str]],
        user_speaker: str = "normaimposter"
    ) -> str:
        """
        Format conversations for GPT-2 training.
        
        Args:
            merged_conversations: Merged [speaker, content] pairs
            user_speaker: Speaker name to use as "me" (other speakers become "you")
            
        Returns:
            Formatted training text
        """
        training_text = []
        
        me_data = ""
        you_data = ""
        
        for speaker, content in merged_conversations:
            if speaker == user_speaker:
                me_data = content
            else:
                you_data = content
            
            # When we have both, create a training pair
            if me_data and you_data:
                training_text.append(f"<s>{me_data}[SEP]{you_data}</s>")
                me_data = ""
                you_data = ""
        
        result = '\n'.join(training_text)
        logger.info(f"Created {len(training_text)} training pairs")
        return result
    
    def process(
        self,
        user_speaker: str = "normaimposter"
    ) -> str:
        """
        Complete processing pipeline.
        
        Args:
            user_speaker: Speaker name to identify as "me"
            
        Returns:
            Formatted training data as string
        """
        logger.info(f"Processing {self.data_file} -> {self.output_file}")
        
        # Load data
        raw_data = self.load_raw_data()
        
        # Extract conversations
        conversations = self.extract_conversations(raw_data)
        
        # Merge consecutive messages
        merged = self.merge_consecutive_messages(conversations)
        
        # Format for training
        training_text = self.format_for_training(merged, user_speaker)
        
        # Save output
        self.output_file.parent.mkdir(parents=True, exist_ok=True)
        with open(self.output_file, 'w', encoding='utf-8') as f:
            f.write(training_text + '\n')
        
        logger.info(f"Saved training data to {self.output_file}")
        return training_text
    
    @classmethod
    def from_csv(
        cls,
        input_path: str,
        output_path: str,
        **kwargs
    ) -> 'ConversationDataProcessor':
        """
        Create processor and run processing.
        
        Args:
            input_path: Input CSV file path
            output_path: Output training file path
            **kwargs: Additional arguments for processor
            
        Returns:
            Processor instance
        """
        processor = cls(input_path, output_path, **kwargs)
        processor.process()
        return processor


def quick_process(
    input_file: str = "data/data3.csv",
    output_file: str = "gpt2_train_data.txt",
    me: str = "normaimposter"
) -> None:
    """
    Quick processing function with default settings.
    
    Args:
        input_file: Input CSV file path
        output_file: Output training file path
        me: Speaker name to identify as "me"
    """
    processor = ConversationDataProcessor(
        data_file=input_file,
        output_file=output_file
    )
    processor.process(user_speaker=me)


def main():
    """CLI entry point."""
    parser = argparse.ArgumentParser(
        description="Process Discord CSV data for MikanGPT training"
    )
    parser.add_argument(
        'input',
        nargs='?',
        default='data/data3.csv',
        help='Input CSV file path'
    )
    parser.add_argument(
        '-o', '--output',
        default='gpt2_train_data.txt',
        help='Output training data file path'
    )
    parser.add_argument(
        '-m', '--me',
        default='normaimposter',
        help='Speaker name to identify as "me"'
    )
    parser.add_argument(
        '-v', '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )
    
    args = parser.parse_args()
    
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    try:
        processor = ConversationDataProcessor(
            data_file=args.input,
            output_file=args.output
        )
        processor.process(user_speaker=args.me)
        print(f"Successfully processed data. Output saved to {args.output}")
    except Exception as e:
        logger.error(f"Processing failed: {e}")
        raise


if __name__ == "__main__":
    main()

