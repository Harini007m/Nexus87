"""
Text-to-Speech Module
Converts recognized text to speech output
"""
import pyttsx3
from typing import Optional
import threading
import queue


class TextToSpeech:
    """
    Text-to-Speech engine using pyttsx3 (offline)
    """
    
    def __init__(self, rate: int = 150, volume: float = 1.0, voice_id: Optional[str] = None):
        """
        Initialize TTS engine
        
        Args:
            rate: Speech rate (words per minute)
            volume: Volume level (0.0 to 1.0)
            voice_id: Voice ID (None for default)
        """
        self.rate = rate
        self.volume = volume
        self.voice_id = voice_id
        
        # Initialize engine
        self.engine = pyttsx3.init()
        self._configure_engine()
        
        # Queue for async speech
        self.speech_queue = queue.Queue()
        self.is_speaking = False
        
        # Start worker thread
        self.worker_thread = threading.Thread(target=self._speech_worker, daemon=True)
        self.worker_thread.start()
    
    def _configure_engine(self):
        """Configure TTS engine properties"""
        # Set rate
        self.engine.setProperty('rate', self.rate)
        
        # Set volume
        self.engine.setProperty('volume', self.volume)
        
        # Set voice if specified
        if self.voice_id:
            self.engine.setProperty('voice', self.voice_id)
    
    def get_available_voices(self):
        """Get list of available voices"""
        voices = self.engine.getProperty('voices')
        return [(voice.id, voice.name) for voice in voices]
    
    def set_voice(self, voice_id: str):
        """Set voice by ID"""
        self.voice_id = voice_id
        self.engine.setProperty('voice', voice_id)
    
    def set_rate(self, rate: int):
        """Set speech rate"""
        self.rate = rate
        self.engine.setProperty('rate', rate)
    
    def set_volume(self, volume: float):
        """Set volume level"""
        self.volume = max(0.0, min(1.0, volume))
        self.engine.setProperty('volume', self.volume)
    
    def speak(self, text: str, blocking: bool = False):
        """
        Convert text to speech
        
        Args:
            text: Text to speak
            blocking: If True, wait for speech to complete
        """
        if not text or text.strip() == "":
            return
        
        if blocking:
            # Blocking speech
            self.engine.say(text)
            self.engine.runAndWait()
        else:
            # Non-blocking speech (add to queue)
            self.speech_queue.put(text)
    
    def _speech_worker(self):
        """Worker thread for async speech"""
        while True:
            try:
                text = self.speech_queue.get()
                if text is None:  # Shutdown signal
                    break
                
                self.is_speaking = True
                self.engine.say(text)
                self.engine.runAndWait()
                self.is_speaking = False
                
            except Exception as e:
                print(f"TTS Error: {e}")
                self.is_speaking = False
    
    def stop(self):
        """Stop current speech"""
        self.engine.stop()
    
    def is_busy(self) -> bool:
        """Check if TTS is currently speaking"""
        return self.is_speaking or not self.speech_queue.empty()
    
    def shutdown(self):
        """Shutdown TTS engine"""
        self.speech_queue.put(None)  # Shutdown signal
        self.worker_thread.join(timeout=2)
        self.engine.stop()


class GTTSTextToSpeech:
    """
    Text-to-Speech using Google TTS (online, requires internet)
    """
    
    def __init__(self, language: str = 'en', slow: bool = False):
        """
        Initialize gTTS
        
        Args:
            language: Language code (e.g., 'en', 'es', 'fr')
            slow: Speak slowly
        """
        try:
            from gtts import gTTS
            import tempfile
            import os
            from playsound import playsound
            
            self.gTTS = gTTS
            self.playsound = playsound
            self.tempfile = tempfile
            self.os = os
            
        except ImportError:
            raise ImportError("gTTS not installed. Install with: pip install gTTS playsound")
        
        self.language = language
        self.slow = slow
    
    def speak(self, text: str):
        """
        Convert text to speech using Google TTS
        
        Args:
            text: Text to speak
        """
        if not text or text.strip() == "":
            return
        
        try:
            # Create TTS object
            tts = self.gTTS(text=text, lang=self.language, slow=self.slow)
            
            # Save to temporary file
            with self.tempfile.NamedTemporaryFile(delete=False, suffix='.mp3') as fp:
                temp_file = fp.name
                tts.save(temp_file)
            
            # Play audio
            self.playsound(temp_file)
            
            # Delete temporary file
            self.os.remove(temp_file)
            
        except Exception as e:
            print(f"gTTS Error: {e}")


def create_tts_engine(engine_type: str = 'pyttsx3', **kwargs) -> object:
    """
    Factory function to create TTS engine
    
    Args:
        engine_type: 'pyttsx3' (offline) or 'gtts' (online)
        **kwargs: Additional arguments for TTS engine
        
    Returns:
        TTS engine instance
    """
    if engine_type.lower() == 'pyttsx3':
        return TextToSpeech(**kwargs)
    elif engine_type.lower() == 'gtts':
        return GTTSTextToSpeech(**kwargs)
    else:
        raise ValueError(f"Unknown engine type: {engine_type}")


# Example usage and testing
if __name__ == "__main__":
    print("Testing Text-to-Speech Module\n")
    
    # Test pyttsx3 (offline)
    print("1. Testing pyttsx3 (offline)...")
    tts = TextToSpeech(rate=150)
    
    # List available voices
    print("\nAvailable voices:")
    voices = tts.get_available_voices()
    for i, (voice_id, voice_name) in enumerate(voices[:5]):  # Show first 5
        print(f"  {i}: {voice_name}")
    
    # Test speech
    print("\nSpeaking: 'Hello, I am your sign language assistant'")
    tts.speak("Hello, I am your sign language assistant", blocking=True)
    
    print("\nSpeaking: 'Thank you for using this system'")
    tts.speak("Thank you for using this system", blocking=True)
    
    # Shutdown
    tts.shutdown()
    
    print("\n2. TTS module test completed!")
    
    # Uncomment to test gTTS (requires internet)
    # print("\n3. Testing gTTS (online)...")
    # gtts = GTTSTextToSpeech()
    # gtts.speak("Hello, this is Google Text to Speech")
