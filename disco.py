"""
Discord Bot Module for MikanGPT

A Discord bot that uses Japanese GPT-2 for text generation and 
autoencoder for image processing. Refactored with proper architecture,
error handling, and configuration management.
"""

import logging
import os
import tempfile
import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import discord
import numpy as np
import torch
from discord.ext import commands
from PIL import Image
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments,
)

import img as img_gen
from datasets import Dataset

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class Config:
    """Configuration manager that loads from config.yaml and .env files."""
    
    _instance = None
    _config = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._load_config()
        return cls._instance
    
    def _load_config(self) -> None:
        """Load configuration from config.yaml."""
        import yaml
        
        config_path = Path(__file__).parent / "config.yaml"
        if config_path.exists():
            with open(config_path, 'r', encoding='utf-8') as f:
                self._config = yaml.safe_load(f)
        else:
            logger.warning("config.yaml not found, using defaults")
            self._config = {}
    
    @property
    def discord_token(self) -> str:
        """Get Discord bot token from environment or config."""
        token = os.getenv('DISCORD_TOKEN', '')
        if not token:
            try:
                token = self._config.get('discord', {}).get('token', '')
            except (AttributeError, TypeError):
                token = ''
        return token
    
    @property
    def model_config(self) -> Dict:
        """Get model configuration."""
        return self._config.get('model', {}).get('text', {})
    
    @property
    def training_config(self) -> Dict:
        """Get training configuration."""
        return self._config.get('training', {}).get('text', {})
    
    @property
    def data_config(self) -> Dict:
        """Get data configuration."""
        return self._config.get('data', {}).get('text', {})
    
    @property
    def context_length(self) -> int:
        """Get max context length for conversation history."""
        return self._config.get('data', {}).get('context_length', 750)


class TextModel:
    """Text generation model wrapper with proper device management."""
    
    def __init__(
        self,
        model_name: Optional[str] = None,
        device: Optional[torch.device] = None
    ):
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model_name = model_name or "rinna/japanese-gpt2-medium"
        self.tokenizer = None
        self.model = None
        self._initialize()
    
    def _initialize(self) -> None:
        """Initialize model and tokenizer."""
        logger.info(f"Loading model: {self.model_name} on {self.device}")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.tokenizer.do_lower_case = True
        
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name)
        self.model.to(self.device)
        self.model.eval()
        
        logger.info("Model loaded successfully")
    
    def generate(
        self,
        prompt: str,
        max_length: Optional[int] = None,
        num_return_sequences: int = 1,
        **kwargs
    ) -> str:
        """
        Generate text response from prompt.
        
        Args:
            prompt: Input text
            max_length: Maximum generation length
            num_return_sequences: Number of sequences to generate
            
        Returns:
            Generated text response
        """
        config = Config().model_config
        max_length = max_length or config.get('max_length', 1500)
        gen_config = config.get('generation', {})
        
        # Prepare input
        input_text = prompt
        input_ids = self.tokenizer.encode(input_text, return_tensors='pt').to(self.device)
        
        # Generate
        generation_kwargs = {
            'do_sample': gen_config.get('do_sample', True),
            'max_length': max_length,
            'num_return_sequences': num_return_sequences,
            'top_p': gen_config.get('top_p', 0.95),
            'top_k': gen_config.get('top_k', 50),
            'no_repeat_ngram_size': gen_config.get('no_repeat_ngram_size', 6),
        }
        generation_kwargs.update(kwargs)
        
        with torch.no_grad():
            out = self.model.generate(input_ids, **generation_kwargs)
        
        # Decode and post-process
        best_response = ""
        best_length = 0
        
        for sent in self.tokenizer.batch_decode(out):
            # Extract response after [SEP]
            if '[SEP]' in sent:
                sent = sent.split('[SEP]')[-1]
            
            # Clean up
            sent = sent.replace('</s>', '')
            sent = sent.replace('<br>', '\n')
            sent = sent.replace('<unk>', '')
            
            # Keep longest meaningful response
            clean_len = len(sent.strip())
            if clean_len > best_length and sent.strip():
                best_response = sent
                best_length = clean_len
        
        return best_response
    
    def train(self, texts: str) -> None:
        """
        Fine-tune model on provided texts.
        
        Args:
            texts: Training data as string
        """
        logger.info("Starting training...")
        
        # Prepare dataset
        train_texts = texts.split('</s>')
        train_encodings = self.tokenizer(
            train_texts,
            truncation=True,
            padding=True
        )
        train_dataset = Dataset.from_dict(train_encodings)
        
        # Data collator
        data_collator = DataCollatorForLanguageModeling(
            tokenizer=self.tokenizer,
            mlm=False
        )
        
        # Training arguments
        train_config = Config().training_config
        training_args = TrainingArguments(
            output_dir="./output",
            overwrite_output_dir=True,
            num_train_epochs=train_config.get('epochs', 2),
            per_device_train_batch_size=train_config.get('batch_size', 1),
            save_steps=train_config.get('save_steps', 10000),
            save_total_limit=train_config.get('save_total_limit', 2),
        )
        
        # Trainer
        trainer = Trainer(
            model=self.model,
            args=training_args,
            data_collator=data_collator,
            train_dataset=train_dataset,
        )
        
        # Train
        trainer.train()
        
        # Save model
        self.model.save_pretrained("./output")
        self.tokenizer.save_pretrained("./output")
        
        logger.info("Training completed and model saved")
    
    def save(self, path: str) -> None:
        """Save model to path."""
        self.model.save_pretrained(path)
        self.tokenizer.save_pretrained(path)


class ConversationManager:
    """Manage conversation context and history."""
    
    def __init__(self, max_length: int = 750):
        self.context = ""
        self.max_length = max_length
    
    def add_interaction(self, user_input: str, bot_response: str) -> None:
        """
        Add a user-bot interaction to context.
        
        Args:
            user_input: User's message
            bot_response: Bot's response
        """
        interaction = f"<s>{bot_response}[SEP]{user_input}</s>"
        self.context += interaction
        
        # Trim context if too long
        if len(self.context) > self.max_length * 2:
            self.context = self.context[len(self.context) // 2:]
    
    def get_prompt(self, current_input: str) -> str:
        """
        Get full prompt for generation.
        
        Args:
            current_input: Current user input
            
        Returns:
            Complete prompt with context
        """
        return f"{self.context}</s><s>{current_input}[SEP]"
    
    def save_to_file(self, filepath: str) -> None:
        """Save context to file."""
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, 'a', encoding='utf-8') as f:
            f.write(self.context)
    
    def load_from_files(self, *filepaths: str) -> None:
        """Load context from files."""
        for filepath in filepaths:
            try:
                if Path(filepath).exists():
                    with open(filepath, 'r', encoding='utf-8') as f:
                        self.context += f.read()
            except Exception as e:
                logger.warning(f"Failed to load {filepath}: {e}")


class ImageProcessor:
    """Handle image processing operations."""
    
    def __init__(self, cache_dir: str = "./cache"):
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
    
    async def process_attachments(
        self,
        attachments: List[discord.Attachment]
    ) -> Tuple[str, List[Path]]:
        """
        Process image attachments from Discord.
        
        Args:
            attachments: List of Discord attachments
            
        Returns:
            Tuple of (image text representation, list of saved file paths)
        """
        saved_paths = []
        
        for attachment in attachments:
            try:
                # Download image
                img_data = await attachment.read()
                
                # Save to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix='.png') as temp_file:
                    temp_file.write(img_data)
                    temp_path = temp_file.name
                
                # Process image
                img = Image.open(temp_path)
                img_resized = img.resize((128, 128))
                
                # Save resized version
                dt_now = datetime.datetime.now()
                save_path = self.cache_dir / f"{dt_now.strftime('%Y_%m_%d_%H_%M_%S')}.png"
                img_resized.save(save_path, quality=90)
                saved_paths.append(save_path)
                
                # Generate image representation
                img_text = img_gen.encode_image(image_path=temp_path)
                image_repr = f"<image>{img_text}</i>"
                
                # Clean up temp file
                Path(temp_path).unlink(missing_ok=True)
                
                return image_repr, saved_paths
                
            except Exception as e:
                logger.error(f"Failed to process attachment: {e}")
                raise
        
        return "", []
    
    def generate_image(self, image_text: str) -> Optional[str]:
        """
        Generate image from text representation.
        
        Args:
            image_text: Text containing <image>...</i> tags
            
        Returns:
            Path to generated image or None
        """
        if "<image>" not in image_text:
            return None
        
        try:
            # Extract image data
            start = image_text.find("<image>") + 7
            end = image_text.find("</i>", start)
            if end == -1:
                end = len(image_text)
            
            image_data = image_text[start:end]
            
            # Generate image
            output_path = self.cache_dir / "output.png"
            img_gen.decode_image(
                latent_string=image_data,
                output_path=str(output_path)
            )
            
            return str(output_path)
            
        except Exception as e:
            logger.error(f"Failed to generate image: {e}")
            return None


class MikanGPTBot(commands.Bot):
    """
    Main Discord bot class for MikanGPT.
    
    Features:
    - Text generation with GPT-2
    - Image processing with autoencoder
    - Conversation context management
    - Automatic learning from conversations
    """
    
    def __init__(self):
        # Configuration
        config = Config()
        intents = discord.Intents.default()
        intents.message_content = True
        
        super().__init__(command_prefix='!', intents=intents)
        
        # Initialize components
        self.text_model = TextModel()
        self.conversation_manager = ConversationManager(
            max_length=config.context_length
        )
        self.image_processor = ImageProcessor()
        
        # Load existing context
        self.conversation_manager.load_from_files(
            config.data_config.get('train_file', 'learn.txt'),
            config.data_config.get('raw_data_file', 'gpt2_train_data.txt')
        )
        
        # Setup
        self._setup_events()
    
    def _setup_events(self) -> None:
        """Setup event handlers."""
        @self.event
        async def on_ready():
            logger.info(f'Logged in as {self.user}')
        
        @self.event
        async def on_message(message: discord.Message):
            # Ignore bot messages
            if message.author.bot:
                return
            
            # Process commands
            if message.content.startswith(self.command_prefix):
                await self.process_commands(message)
                return
            
            # Process regular messages
            await self._handle_message(message)
    
    async def _handle_message(self, message: discord.Message) -> None:
        """
        Handle an incoming message.
        
        Args:
            message: Discord message to process
        """
        try:
            # Handle image attachments
            image_repr = ""
            saved_paths = []
            if message.attachments:
                image_repr, saved_paths = await self.image_processor.process_attachments(
                    message.attachments
                )
            
            # Prepare input
            text = message.content
            if image_repr:
                text = image_repr + " " + text
            
            # Generate response
            prompt = self.conversation_manager.get_prompt(text)
            response = self.text_model.generate(prompt)
            
            if not response:
                response = "???"
            
            # Handle image generation requests
            image_path = None
            if "<image>" in response:
                image_path = self.image_processor.generate_image(response)
                if image_path:
                    response = response.replace(
                        f"<image>{response.split('<image>')[1].split('</i>')[0]}</i>",
                        ""
                    ).strip()
            
            # Save interaction to context
            self.conversation_manager.add_interaction(text, response)
            self.conversation_manager.save_to_file(
                Config().data_config.get('train_file', 'learn.txt')
            )
            
            # Send response
            if image_path:
                await message.channel.send(
                    response if response else "Image generated!",
                    file=discord.File(image_path)
                )
            else:
                await message.channel.send(response)
            
            logger.info(f"Response sent to {message.author}: {response[:50]}...")
            
        except Exception as e:
            logger.error(f"Failed to handle message: {e}")
            await message.channel.send("Sorry, something went wrong.")
    
    async def learn(self, texts: str) -> None:
        """Trigger model training."""
        await self.tree.sync()
        self.text_model.train(texts)
    
    def run_bot(self) -> None:
        """Run the bot."""
        token = Config().discord_token
        if not token:
            logger.error("Discord token not found. Please set DISCORD_TOKEN in .env or config.yaml")
            return
        
        logger.info("Starting MikanGPT bot...")
        self.run(token)


def sleeper(model: TextModel) -> None:
    """
    Background learning function.
    
    Args:
        model: Text model to train
    """
    logger.info("Starting sleep learning...")
    
    # Load training data
    texts = ""
    for filepath in ['learn.txt', 'gpt2_train_data.txt']:
        try:
            if Path(filepath).exists():
                with open(filepath, 'r', encoding='UTF-8') as f:
                    texts += f.read()
        except Exception as e:
            logger.warning(f"Failed to load {filepath}: {e}")
    
    if texts:
        # Train image model first
        try:
            img_gen.train_autoencoder()
        except Exception as e:
            logger.warning(f"Image training skipped: {e}")
        
        # Train text model
        model.train(texts)
        logger.info("Sleep learning completed")
    else:
        logger.warning("No training data found")


def main():
    """Main entry point."""
    bot = MikanGPTBot()
    bot.run_bot()


if __name__ == "__main__":
    main()

