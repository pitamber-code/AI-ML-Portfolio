"""
AI Chatbot with Memory & Personality
======================================
A context-aware chatbot built with NLP techniques featuring:
- Conversation memory & history management
- Intent recognition & entity extraction
- Multiple personality modes
- Sentiment analysis integration
- Export conversation logs
"""

import os
import json
import time
import random
import re
from datetime import datetime
from typing import Optional
from dataclasses import dataclass, field, asdict
from collections import deque

# Optional: Use transformers if available, else fallback to rule-based
try:
    from transformers import pipeline
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False


# ─── Data Structures ──────────────────────────────────────────────────────────

@dataclass
class Message:
    role: str          # "user" or "assistant"
    content: str
    timestamp: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    intent: Optional[str] = None
    sentiment: Optional[str] = None


@dataclass
class ConversationSession:
    session_id: str
    personality: str
    messages: list = field(default_factory=list)
    created_at: str = field(default_factory=lambda: datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
    user_name: Optional[str] = None


# ─── Intent Classifier ────────────────────────────────────────────────────────

class IntentClassifier:
    """Rule-based intent classifier with pattern matching."""

    INTENTS = {
        "greeting":      [r"\b(hi|hello|hey|howdy|greetings|good morning|good evening)\b"],
        "farewell":      [r"\b(bye|goodbye|see you|take care|exit|quit|cya)\b"],
        "gratitude":     [r"\b(thanks|thank you|thx|grateful|appreciate)\b"],
        "help":          [r"\b(help|assist|support|guide|how do|how to|what can)\b"],
        "weather":       [r"\b(weather|temperature|rain|sunny|forecast|climate)\b"],
        "time":          [r"\b(what time|current time|today|date|day)\b"],
        "joke":          [r"\b(joke|funny|laugh|humor|tell me something)\b"],
        "name_query":    [r"\b(your name|who are you|what are you|call you)\b"],
        "capabilities":  [r"\b(what can you do|capabilities|features|abilities)\b"],
        "affirmation":   [r"\b(yes|yeah|yep|sure|okay|ok|absolutely|definitely)\b"],
        "negation":      [r"\b(no|nope|nah|not really|i don't|i don't think)\b"],
        "unknown":       [],
    }

    def classify(self, text: str) -> str:
        text_lower = text.lower()
        for intent, patterns in self.INTENTS.items():
            if intent == "unknown":
                continue
            for pattern in patterns:
                if re.search(pattern, text_lower):
                    return intent
        return "unknown"


# ─── Sentiment Analyzer ───────────────────────────────────────────────────────

class SentimentAnalyzer:
    """Lightweight lexicon-based sentiment analyzer."""

    POSITIVE_WORDS = {"great", "good", "awesome", "excellent", "wonderful", "love",
                      "happy", "fantastic", "amazing", "nice", "perfect", "brilliant"}
    NEGATIVE_WORDS = {"bad", "terrible", "awful", "horrible", "hate", "sad",
                      "worst", "poor", "disappointing", "angry", "frustrated", "upset"}

    def analyze(self, text: str) -> str:
        words = set(text.lower().split())
        pos = len(words & self.POSITIVE_WORDS)
        neg = len(words & self.NEGATIVE_WORDS)
        if pos > neg:
            return "positive"
        elif neg > pos:
            return "negative"
        return "neutral"


# ─── Response Generator ───────────────────────────────────────────────────────

class ResponseGenerator:
    """Generates contextual responses based on intent and personality."""

    RESPONSES = {
        "greeting": [
            "Hello! Great to see you! How can I brighten your day?",
            "Hey there! I'm ready to chat. What's on your mind?",
            "Hi! Welcome back. What can I help you with today?",
        ],
        "farewell": [
            "Goodbye! It was a pleasure chatting with you. Take care!",
            "See you later! Don't hesitate to come back anytime.",
            "Bye! Hope I was helpful. Have a wonderful day!",
        ],
        "gratitude": [
            "You're very welcome! Happy to help anytime.",
            "Glad I could assist! Is there anything else you need?",
            "My pleasure! That's what I'm here for.",
        ],
        "joke": [
            "Why do programmers prefer dark mode? Because light attracts bugs! 🐛",
            "Why did the neural network break up? It had too many layers. 🧠",
            "How many programmers does it take to change a light bulb? None — that's a hardware problem! 💡",
            "I asked my AI to tell me a joke. It said 'I'm still learning...' 😄",
        ],
        "name_query": [
            "I'm Aria, your AI assistant! Nice to meet you. 🤖",
            "You can call me Aria! I'm an AI chatbot here to help you.",
        ],
        "capabilities": [
            "I can chat with you, tell jokes, answer questions, help brainstorm ideas, and more! What would you like to do?",
            "My capabilities include: conversational chat, intent detection, mood tracking, and basic Q&A. What do you need?",
        ],
        "time": [
            f"The current time is {datetime.now().strftime('%I:%M %p')} and today is {datetime.now().strftime('%A, %B %d, %Y')}.",
        ],
        "weather": [
            "I don't have live weather data, but I recommend checking weather.com or your local weather app! ☀️🌧️",
        ],
        "help": [
            "I'm here to help! You can ask me questions, request a joke, or just have a friendly chat. What do you need?",
        ],
        "affirmation": [
            "Awesome! Let's do it. 🚀",
            "Great! What would you like to talk about?",
        ],
        "negation": [
            "No worries at all! Let me know what I can do for you.",
            "Okay, understood! Feel free to ask me anything else.",
        ],
        "unknown": [
            "That's an interesting point! Could you tell me more?",
            "Hmm, I'm still learning. Can you rephrase that for me?",
            "Interesting! I'm not quite sure how to respond, but I'm listening.",
            "I'd love to help more with that. Can you elaborate?",
        ],
    }

    PERSONALITY_MODIFIERS = {
        "friendly": {"prefix": "", "emoji_chance": 0.7},
        "professional": {"prefix": "Certainly. ", "emoji_chance": 0.0},
        "humorous": {"prefix": "Ha! ", "emoji_chance": 1.0},
    }

    EMOJIS = ["😊", "✨", "🌟", "👍", "💡", "🤔", "🎉", "🚀"]

    def generate(self, intent: str, sentiment: str, personality: str = "friendly",
                 context: list = None) -> str:
        responses = self.RESPONSES.get(intent, self.RESPONSES["unknown"])
        response = random.choice(responses)

        # Apply personality modifiers
        mod = self.PERSONALITY_MODIFIERS.get(personality, self.PERSONALITY_MODIFIERS["friendly"])
        if mod["prefix"] and not response.startswith(mod["prefix"]):
            response = mod["prefix"] + response

        # Add emoji based on personality
        if random.random() < mod["emoji_chance"] and not any(e in response for e in self.EMOJIS):
            response += f" {random.choice(self.EMOJIS)}"

        # Respond to negative sentiment with empathy
        if sentiment == "negative" and intent not in ("farewell", "joke"):
            empathy_prefix = random.choice([
                "I sense you might be frustrated. I'm here to help! ",
                "I understand things can be tough. Let's work through this together. ",
            ])
            response = empathy_prefix + response

        return response


# ─── Main Chatbot Class ───────────────────────────────────────────────────────

class Chatbot:
    """
    A full-featured AI chatbot with memory, intent recognition,
    sentiment analysis, and multiple personality modes.
    """

    PERSONALITIES = ["friendly", "professional", "humorous"]

    def __init__(self, name: str = "Aria", personality: str = "friendly",
                 memory_size: int = 10):
        self.name = name
        self.personality = personality
        self.intent_classifier = IntentClassifier()
        self.sentiment_analyzer = SentimentAnalyzer()
        self.response_generator = ResponseGenerator()
        self.memory = deque(maxlen=memory_size)
        self.session = ConversationSession(
            session_id=f"session_{int(time.time())}",
            personality=personality,
        )
        print(f"\n{'='*60}")
        print(f"  🤖 {self.name} — AI Chatbot  |  Personality: {personality.title()}")
        print(f"{'='*60}")
        print(f"  Type 'quit' to exit | 'history' to view chat log")
        print(f"  'export' to save conversation | 'switch <mode>' to change personality")
        print(f"{'='*60}\n")

    def process_input(self, user_input: str) -> str:
        """Process user input and return a response."""
        user_input = user_input.strip()
        if not user_input:
            return "Please say something! I'm listening. 👂"

        # Classify intent and sentiment
        intent = self.intent_classifier.classify(user_input)
        sentiment = self.sentiment_analyzer.analyze(user_input)

        # Log user message
        user_msg = Message(role="user", content=user_input, intent=intent, sentiment=sentiment)
        self.session.messages.append(asdict(user_msg))
        self.memory.append(user_input)

        # Generate response
        context = list(self.memory)
        response = self.response_generator.generate(
            intent, sentiment, self.personality, context
        )

        # Log assistant message
        bot_msg = Message(role="assistant", content=response, intent=intent)
        self.session.messages.append(asdict(bot_msg))

        return response

    def switch_personality(self, personality: str) -> str:
        if personality in self.PERSONALITIES:
            self.personality = personality
            self.session.personality = personality
            return f"Personality switched to '{personality}'. Let's continue! 🔄"
        return f"Invalid personality. Choose from: {', '.join(self.PERSONALITIES)}"

    def get_history(self) -> str:
        if not self.session.messages:
            return "No conversation history yet."
        lines = [f"\n{'─'*50}", "📜 CONVERSATION HISTORY", f"{'─'*50}"]
        for msg in self.session.messages:
            role_icon = "👤" if msg["role"] == "user" else "🤖"
            lines.append(f"{role_icon} [{msg['timestamp']}] {msg['role'].upper()}: {msg['content']}")
            if msg.get("intent"):
                lines.append(f"   Intent: {msg['intent']} | Sentiment: {msg.get('sentiment', 'N/A')}")
        return "\n".join(lines)

    def export_conversation(self, filename: str = None) -> str:
        filename = filename or f"conversation_{self.session.session_id}.json"
        with open(filename, "w") as f:
            json.dump(asdict(self.session), f, indent=2)
        return f"Conversation exported to '{filename}'"

    def chat(self):
        """Start the interactive chat loop."""
        print(f"🤖 {self.name}: Hello! I'm {self.name}, your AI assistant. How can I help you today?\n")

        while True:
            try:
                user_input = input("👤 You: ").strip()

                if not user_input:
                    continue
                if user_input.lower() in ("quit", "exit", "bye"):
                    print(f"\n🤖 {self.name}: {self.process_input(user_input)}")
                    print(f"\n{'='*60}\n  Session ended. Total messages: {len(self.session.messages)}\n{'='*60}\n")
                    break
                elif user_input.lower() == "history":
                    print(self.get_history())
                elif user_input.lower() == "export":
                    print(f"\n✅ {self.export_conversation()}\n")
                elif user_input.lower().startswith("switch "):
                    mode = user_input.split(" ", 1)[1].strip()
                    print(f"\n🤖 {self.name}: {self.switch_personality(mode)}\n")
                else:
                    response = self.process_input(user_input)
                    print(f"\n🤖 {self.name}: {response}\n")

            except KeyboardInterrupt:
                print(f"\n\n🤖 {self.name}: Goodbye! Have a great day! 👋")
                break


def main():
    bot = Chatbot(name="Aria", personality="friendly", memory_size=15)
    bot.chat()


if __name__ == "__main__":
    main()
