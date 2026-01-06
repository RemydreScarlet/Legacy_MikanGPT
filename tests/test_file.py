"""
Unit tests for file.py (Data Processing module)
"""

import csv
import os
import tempfile
from pathlib import Path
from unittest.mock import patch

import pytest

# Import module under test
import sys
sys.path.insert(0, str(Path(__file__).parent.parent))

from file import (
    ConversationDataProcessor,
    quick_process,
)


class TestConversationDataProcessor:
    """Tests for ConversationDataProcessor class."""
    
    @pytest.fixture
    def sample_csv(self):
        """Create a sample CSV file for testing."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            # Header
            writer.writerow(['Author', 'Content', 'Timestamp', '', 'Attachments', 'Reactions'])
            # Data rows
            writer.writerow(['user1', 'Hello', '2023-01-01', '', '', ''])
            writer.writerow(['user2', 'Hi there!', '2023-01-01', '', '', ''])
            writer.writerow(['user1', 'How are you?', '2023-01-01', '', '', ''])
            writer.writerow(['user2', 'I am good!', '2023-01-01', '', '', ''])
            writer.writerow(['user1', 'Nice to meet you', '2023-01-01', '', '', ''])
        
        yield f.name
        
        # Cleanup
        if os.path.exists(f.name):
            os.remove(f.name)
    
    @pytest.fixture
    def sample_csv_with_consecutive(self):
        """Create CSV with consecutive messages from same speaker."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            # Header
            writer.writerow(['Author', 'Content', 'Timestamp', '', 'Attachments', 'Reactions'])
            # Data rows - user1 has consecutive messages
            writer.writerow(['user1', 'First message', '2023-01-01', '', '', ''])
            writer.writerow(['user1', 'Second message', '2023-01-01', '', '', ''])
            writer.writerow(['user1', 'Third message', '2023-01-01', '', '', ''])
            writer.writerow(['user2', 'Response', '2023-01-01', '', '', ''])
        
        yield f.name
        
        # Cleanup
        if os.path.exists(f.name):
            os.remove(f.name)
    
    def test_load_raw_data(self, sample_csv):
        """Test loading raw data from CSV."""
        processor = ConversationDataProcessor(
            data_file=sample_csv,
            output_file='/tmp/output.txt',
            speaker_column=0,
            content_column=1
        )
        
        raw_data = processor.load_raw_data()
        
        assert len(raw_data) == 5  # 5 data rows
        assert len(raw_data[0]) >= 2  # At least speaker and content
    
    def test_load_nonexistent_file(self):
        """Test error handling for nonexistent file."""
        processor = ConversationDataProcessor(
            data_file='/nonexistent/file.csv',
            output_file='/tmp/output.txt'
        )
        
        with pytest.raises(FileNotFoundError):
            processor.load_raw_data()
    
    def test_load_empty_file(self):
        """Test error handling for empty CSV."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            # Only header
            writer.writerow(['Author', 'Content'])
        
        try:
            processor = ConversationDataProcessor(
                data_file=f.name,
                output_file='/tmp/output.txt'
            )
            
            with pytest.raises(ValueError):
                processor.load_raw_data()
        finally:
            os.remove(f.name)
    
    def test_extract_conversations(self, sample_csv):
        """Test extracting speaker-content pairs."""
        processor = ConversationDataProcessor(
            data_file=sample_csv,
            output_file='/tmp/output.txt',
            speaker_column=0,
            content_column=1
        )
        
        raw_data = processor.load_raw_data()
        conversations = processor.extract_conversations(raw_data)
        
        assert len(conversations) == 5
        assert all(len(c) == 2 for c in conversations)
        assert conversations[0] == ['user1', 'Hello']
        assert conversations[1] == ['user2', 'Hi there!']
    
    def test_extract_skips_empty_content(self):
        """Test that empty content is skipped."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(['Author', 'Content'])
            writer.writerow(['user1', 'Valid message'])
            writer.writerow(['user2', ''])
            writer.writerow(['user1', 'Another message'])
        
        try:
            processor = ConversationDataProcessor(
                data_file=f.name,
                output_file='/tmp/output.txt'
            )
            
            raw_data = processor.load_raw_data()
            conversations = processor.extract_conversations(raw_data)
            
            assert len(conversations) == 2
            assert conversations[1] == ['user1', 'Another message']
        finally:
            os.remove(f.name)
    
    def test_merge_consecutive_messages(self, sample_csv_with_consecutive):
        """Test merging consecutive messages from same speaker."""
        processor = ConversationDataProcessor(
            data_file=sample_csv_with_consecutive,
            output_file='/tmp/output.txt'
        )
        
        conversations = [
            ['user1', 'First message'],
            ['user1', 'Second message'],
            ['user1', 'Third message'],
            ['user2', 'Response'],
        ]
        
        merged = processor.merge_consecutive_messages(conversations)
        
        assert len(merged) == 2
        assert merged[0][0] == 'user1'
        assert 'First message' in merged[0][1]
        assert 'Second message' in merged[0][1]
        assert 'Third message' in merged[0][1]
        assert merged[1] == ['user2', 'Response']
    
    def test_format_for_training(self, sample_csv):
        """Test formatting for GPT-2 training."""
        processor = ConversationDataProcessor(
            data_file=sample_csv,
            output_file='/tmp/output.txt'
        )
        
        merged = [
            ['user1', 'Hello'],
            ['user2', 'Hi there!'],
            ['user1', 'How are you?'],
            ['user2', 'I am good!'],
            ['user1', 'Nice to meet you'],
        ]
        
        training_text = processor.format_for_training(merged, user_speaker='user1')
        
        assert '<s>' in training_text
        assert '[SEP]' in training_text
        assert '</s>' in training_text
        
        # Check that pairs are formed correctly
        lines = training_text.strip().split('\n')
        assert len(lines) == 2  # Two complete pairs
    
    def test_format_for_training_with_different_me(self, sample_csv):
        """Test formatting with different 'me' speaker."""
        processor = ConversationDataProcessor(
            data_file=sample_csv,
            output_file='/tmp/output.txt'
        )
        
        merged = [
            ['user1', 'Hello'],
            ['user2', 'Hi there!'],
        ]
        
        # user2 is "me"
        training_text = processor.format_for_training(merged, user_speaker='user2')
        
        # Should have user2's message as "me" (first in pair)
        assert 'Hi there!' in training_text
        assert 'Hello' in training_text
    
    def test_process_pipeline(self, sample_csv):
        """Test complete processing pipeline."""
        with tempfile.NamedTemporaryFile(suffix='.txt', delete=False) as f:
            output_path = f.name
        
        try:
            processor = ConversationDataProcessor(
                data_file=sample_csv,
                output_file=output_path
            )
            
            result = processor.process(user_speaker='user1')
            
            # Check output file exists
            assert os.path.exists(output_path)
            
            # Check content
            with open(output_path, 'r') as f:
                content = f.read()
            
            assert '<s>' in content
            assert '[SEP]' in content
            assert '</s>' in content
            
        finally:
            if os.path.exists(output_path):
                os.remove(output_path)
    
    def test_empty_conversations(self):
        """Test handling of empty conversation list."""
        processor = ConversationDataProcessor(
            data_file='/nonexistent.csv',
            output_file='/tmp/output.txt'
        )
        
        merged = processor.merge_consecutive_messages([])
        assert merged == []
        
        training_text = processor.format_for_training([])
        assert training_text == ""
    
    def test_single_conversation(self):
        """Test handling of single conversation."""
        processor = ConversationDataProcessor(
            data_file='/nonexistent.csv',
            output_file='/tmp/output.txt'
        )
        
        merged = [['user1', 'Hello']]
        training_text = processor.format_for_training(merged)
        
        # Single message from one speaker should not create a pair
        assert training_text.strip() == ""
    
    def test_custom_column_indices(self):
        """Test with custom column indices."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(['Col0', 'Col1', 'Col2', 'Col3', 'Col4', 'Col5'])
            # Use Col2 for speaker and Col4 for content
            writer.writerow(['skip', 'skip', 'speaker', 'skip', 'content', 'skip'])
        
        try:
            processor = ConversationDataProcessor(
                data_file=f.name,
                output_file='/tmp/output.txt',
                speaker_column=2,
                content_column=4
            )
            
            raw_data = processor.load_raw_data()
            conversations = processor.extract_conversations(raw_data)
            
            assert conversations[0] == ['speaker', 'content']
        finally:
            os.remove(f.name)


class TestQuickProcess:
    """Tests for quick_process function."""
    
    def test_quick_process_creates_file(self):
        """Test that quick_process creates output file."""
        # Create temp input file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(['Author', 'Content'])
            writer.writerow(['user1', 'Hello'])
            writer.writerow(['user2', 'Hi'])
            input_path = f.name
        
        output_path = '/tmp/test_output.txt'
        
        try:
            quick_process(input_path, output_path, me='user1')
            
            assert os.path.exists(output_path)
            
            with open(output_path, 'r') as f:
                content = f.read()
            
            assert '<s>' in content
            
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists(output_path):
                os.remove(output_path)
    
    def test_quick_process_with_defaults(self):
        """Test quick_process with default parameters."""
        # Create a properly structured input file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(['Author', 'Content', 'Timestamp', '', 'Attachments', 'Reactions'])
            writer.writerow(['normaimposter', 'Hello', '2023-01-01', '', '', ''])
            writer.writerow(['other', 'Hi there', '2023-01-01', '', '', ''])
            input_path = f.name
        
        # Should use default output path
        try:
            quick_process(input_file=input_path, me='normaimposter')
            
            assert os.path.exists('gpt2_train_data.txt')
            
        finally:
            if os.path.exists(input_path):
                os.remove(input_path)
            if os.path.exists('gpt2_train_data.txt'):
                os.remove('gpt2_train_data.txt')


class TestEdgeCases:
    """Tests for edge cases."""
    
    def test_row_with_insufficient_columns(self):
        """Test handling of rows with insufficient columns."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False) as f:
            writer = csv.writer(f)
            writer.writerow(['Author', 'Content'])
            writer.writerow(['user1', 'Valid'])
            writer.writerow(['only_one_column'])  # Insufficient columns
        
        try:
            processor = ConversationDataProcessor(
                data_file=f.name,
                output_file='/tmp/output.txt'
            )
            
            raw_data = processor.load_raw_data()
            conversations = processor.extract_conversations(raw_data)
            
            # Should only include valid rows
            assert len(conversations) == 1
            assert conversations[0] == ['user1', 'Valid']
            
        finally:
            os.remove(f.name)
    
    def test_unicode_content(self):
        """Test handling of unicode content (Japanese text)."""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.csv', delete=False, encoding='utf-8') as f:
            writer = csv.writer(f)
            writer.writerow(['Author', 'Content'])
            writer.writerow(['ユーザー1', 'こんにちは'])
            writer.writerow(['ユーザー2', '元気？'])
        
        try:
            processor = ConversationDataProcessor(
                data_file=f.name,
                output_file='/tmp/output.txt'
            )
            
            raw_data = processor.load_raw_data()
            conversations = processor.extract_conversations(raw_data)
            
            assert len(conversations) == 2
            assert 'こんにちは' in conversations[0][1]
            
        finally:
            os.remove(f.name)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])

