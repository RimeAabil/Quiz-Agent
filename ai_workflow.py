"""
ai_workflow.py - Enhanced AI-Powered Quiz Generation, Evaluation, and Feedback
COMPLETELY FIXED VERSION with robust error handling, API integration, and reliability
"""

import json
import os
import logging
from typing import Dict, Any, List, Optional, Tuple
from datetime import datetime
import re
import traceback
import asyncio
from functools import wraps
import time
import requests
import random  
import uuid
import re


# CrewAI imports with error handling
try:
    from crewai import Agent, Task, Crew
    from langchain_groq import ChatGroq
    CREWAI_AVAILABLE = True
except ImportError as e:
    logging.warning(f"CrewAI not available: {e}")
    CREWAI_AVAILABLE = False

# Load environment variables
from dotenv import load_dotenv
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def retry_on_failure(max_retries: int = 3, delay: float = 1.0):
    """Decorator to retry functions on failure with exponential backoff"""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except Exception as e:
                    if attempt == max_retries - 1:
                        logger.error(f"Function {func.__name__} failed after {max_retries} attempts: {str(e)}")
                        raise e
                    
                    wait_time = delay * (2 ** attempt)  # Exponential backoff
                    logger.warning(f"Attempt {attempt + 1} failed for {func.__name__}: {str(e)}. Retrying in {wait_time}s...")
                    time.sleep(wait_time)
            return None
        return wrapper
    return decorator


class AIWorkflowManager:
    """Manages AI workflow operations with proper error handling and fallbacks"""
    
    def __init__(self):
        self.groq_api_key = os.getenv("GROQ_API_KEY")
        self.available_model = None
        self.max_tokens = 4096
        self.connection_verified = False
        self._initialize_llm()
    
    def _test_groq_connection(self) -> bool:
        """Test direct Groq API connection"""
        if not self.groq_api_key:
            logger.error("GROQ_API_KEY not found in environment variables")
            return False
        
        test_models = [
            "mixtral-8x7b-32768",  # Better model first
            "gemma2-9b-it",
            "llama-3.1-8b-instant",
            "llama3-8b-8192", 
        ]
        
        headers = {
            "Authorization": f"Bearer {self.groq_api_key}",
            "Content-Type": "application/json"
        }
        
        for model in test_models:
            try:
                test_payload = {
                    "messages": [{"role": "user", "content": "Hello"}],
                    "model": model,
                    "max_tokens": 10
                }
                
                response = requests.post(
                    "https://api.groq.com/openai/v1/chat/completions",
                    headers=headers,
                    json=test_payload,
                    timeout=10
                )
                
                if response.status_code == 200:
                    self.available_model = model
                    logger.info(f"Successfully connected to Groq model: {model}")
                    return True
                elif response.status_code == 401:
                    logger.error("Invalid Groq API key")
                    return False
                else:
                    logger.warning(f"Model {model} failed with status {response.status_code}")
                    
            except Exception as e:
                logger.warning(f"Connection test failed for {model}: {str(e)}")
                continue
        
        logger.error("All Groq model connection tests failed")
        return False
    

    

    def _initialize_llm(self) -> bool:
        """Initialize and test LLM connection"""
        # First test direct API connection
        if not self._test_groq_connection():
            return False
        
        if not CREWAI_AVAILABLE:
            logger.error("CrewAI not available - cannot initialize LLM")
            return False
        
        try:
            # Test CrewAI integration with verified model
            test_llm = ChatGroq(
                groq_api_key=self.groq_api_key,
                model_name=self.available_model,
                temperature=0.3,
                max_tokens=100,
                timeout=30
            )
            
            # Test the CrewAI integration
            response = test_llm.invoke("Test")
            if response:
                self.connection_verified = True
                logger.info(f"CrewAI integration verified with model: {self.available_model}")
                return True
                
        except Exception as e:
            logger.error(f"CrewAI integration failed: {str(e)}")
            self.connection_verified = False
            return False
        
        return False
    
    def _create_llm(self, temperature: float = 0.3, max_tokens: int = None) -> Optional[ChatGroq]:
        """Create LLM instance with current settings"""
        if not self.connection_verified or not self.available_model or not CREWAI_AVAILABLE:
            return None
        
        try:
            return ChatGroq(
                groq_api_key=self.groq_api_key,
                model_name=f"groq/{self.available_model}",
                temperature=temperature,
                max_tokens=max_tokens or self.max_tokens,
                timeout=60
            )
        except Exception as e:
            logger.error(f"Failed to create LLM: {str(e)}")
            return None


def convert_structured_content_to_text(structured_content: List[Dict[str, Any]]) -> str:
    """Convert structured content to clean text for LLM processing"""
    if not structured_content:
        logger.warning("No structured content provided")
        return ""
    
    text_parts = []
    
    try:
        for section in structured_content:
            section_title = section.get('title', '').strip()
            if section_title:
                text_parts.append(f"## {section_title}")
            
            # Handle different content structures
            content = section.get('content', '')
            if content and isinstance(content, str):
                text_parts.append(content.strip())
            
            # Process parts if they exist
            for part in section.get('parts', []):
                if part.get('type') == 'text':
                    content = part.get('content', '').strip()
                    if content:
                        text_parts.append(content)
                elif part.get('type') == 'code':
                    language = part.get('language', 'code').strip()
                    code = part.get('code', '').strip()
                    if code:
                        text_parts.append(f"Code example ({language}):")
                        text_parts.append(code)
            
            # Process subsections
            for subsection in section.get('subsections', []):
                subsection_title = subsection.get('title', '').strip()
                if subsection_title:
                    text_parts.append(f"### {subsection_title}")
                
                content = subsection.get('content', '').strip()
                if content:
                    text_parts.append(content)
        
        return '\n\n'.join(text_parts)
    
    except Exception as e:
        logger.error(f"Error converting structured content: {str(e)}")
        return ""

@retry_on_failure(max_retries=2)
def generate_quiz(profile: Dict[str, Any], course_id: str, chapter_id: str, 
                  structured_content: List[Dict[str, Any]], topics: List[str], 
                  difficulty: str, num_questions: int = 5) -> Dict[str, Any]:
    """Generate personalized quiz using CrewAI with Groq LLM - FIXED VERSION"""
    try:
        manager = AIWorkflowManager()
        llm = manager._create_llm(temperature=0.7, max_tokens=4000)

        if not llm:
            raise Exception("Failed to create LLM instance")
        
        content_text = convert_structured_content_to_text(structured_content)
        if not content_text:
            raise Exception("No valid content for quiz generation")
        
        # Agent and task setup
        question_generator = Agent(
            role="Quiz Question Generator",
            goal="Generate diverse multiple-choice questions from the chapter content",
            backstory="You are an expert educator specializing in creating engaging quiz questions that test key concepts. Ensure questions cover main topics and are at the appropriate difficulty level.",
            llm=manager._create_llm(temperature=0.7, max_tokens=4000),
            verbose=True
        )
        
        options_generator = Agent(
            role="Options and Answer Creator",
            goal="Create plausible multiple-choice options and select correct answer with explanation",
            backstory="You are a skilled test designer who creates tricky but fair options for questions. Always provide exactly 4 options, one correct, and a detailed explanation.",
            llm=manager._create_llm(temperature=0.7, max_tokens=4000),
            verbose=True
        )
        
        evaluator = Agent(
            role="Quiz Quality Evaluator",
            goal="Evaluate and refine quiz questions for accuracy, relevance, and quality",
            backstory="You are a meticulous reviewer who ensures quiz questions are clear, accurate, and educationally valuable. Suggest improvements if needed.",
            llm=manager._create_llm(temperature=0.7, max_tokens=4000),
            verbose=True
        )
        
        generate_questions_task = Task(
            description=f"""
            Generate {num_questions} multiple-choice questions based on the chapter content.
            Difficulty: {difficulty}
            Topics to cover: {', '.join(topics)}
            User profile for personalization: {json.dumps(profile)}
            
            Content:
            <content>
            {content_text[:3000]}
            </content>
            
            For each question, provide:
            - Question text
            - Topic
            - Difficulty
            
            Output as JSON list of questions.
            """,
            agent=question_generator,
            expected_output=f"A JSON list of {num_questions} questions with text, topic, difficulty"
        )
        
        generate_options_task = Task(
            description="""
            For each generated question, create:
            - 4 plausible options (A, B, C, D)
            - Correct answer (one of the options)
            - Detailed explanation why it's correct and why others are wrong
            
            Ensure options are balanced and tricky but fair.
            Use the content for accuracy.
            Output as JSON list of questions with added options, correct_answer, explanation.
            """,
            agent=options_generator,
            context=[generate_questions_task],
            expected_output="JSON list of questions with added options, correct_answer, explanation"
        )
        
        evaluate_task = Task(
            description="""
            Review each question:
            - Check accuracy against content
            - Ensure difficulty matches
            - Verify options are plausible
            - Rate quality 1-5
            - Suggest refinements if score <4
            
            Output a JSON object with a 'questions' key containing the validated list of questions. 
            Format: {"questions": [{"Question text": "...", "Topic": "...", "Difficulty": "...", "Options": [...], "Correct_answer": "...", "Explanation": "..."}, ...]}
            Do not include any additional text, logs, or markdown outside the JSON object.
            """,
            agent=evaluator,
            context=[generate_options_task],
            expected_output="JSON object with 'questions' key containing validated questions"
        )
        
        quiz_crew = Crew(
            agents=[question_generator, options_generator, evaluator],
            tasks=[generate_questions_task, generate_options_task, evaluate_task],
            verbose=True
        )
        
        result = quiz_crew.kickoff()

        # Handle CrewOutput - same as before
        if hasattr(result, "final_output"):
            raw_output = result.final_output
        elif hasattr(result, "raw"):
            raw_output = result.raw
        elif hasattr(result, "to_dict"):
            raw_output = result.to_dict()
        else:
            raw_output = str(result)

        # Parse JSON - same as before
        if isinstance(raw_output, str):
            match = re.search(r'\{.*"questions"\s*:.*\}', raw_output, re.DOTALL)
            if not match:
                match = re.search(r'\[.*\]', raw_output, re.DOTALL)
            if match:
                json_str = match.group(0)
                json_str = clean_json_string(json_str)
                try:
                    quiz_json = json.loads(json_str)
                except json.JSONDecodeError as e:
                    logger.error(f"JSON parsing failed: {str(e)}")
                    raise ValueError(f"Invalid JSON found in Crew output: {str(e)}")
            else:
                logger.error("No valid JSON found in Crew output")
                raise ValueError("No valid JSON found in Crew output")
        else:
            quiz_json = raw_output

        # Extract questions
        if isinstance(quiz_json, list):
            raw_questions = quiz_json
        elif isinstance(quiz_json, dict) and "questions" in quiz_json:
            raw_questions = quiz_json["questions"]
        else:
            logger.error(f"Unexpected quiz format: {type(quiz_json)}")
            raise ValueError(f"Unexpected quiz format returned from AI: {type(quiz_json)}")

        # FIXED: Normalize questions to ensure consistent format
        logger.info("Normalizing quiz questions...")
        normalized_questions = normalize_quiz_questions(raw_questions)
        
        if not normalized_questions:
            raise ValueError("No valid questions after normalization")

        quiz_data = {
            'questions': normalized_questions,
            'metadata': {
                'generation_method': 'crewai_groq',
                'model': manager.available_model,
                'timestamp': datetime.now().isoformat()
            }
        }

        # Validate normalized quiz
        is_valid, error_msg = validate_quiz_questions(quiz_data)
        if not is_valid:
            logger.error(f"Generated quiz validation failed: {error_msg}")
            raise ValueError(f"Generated quiz validation failed: {error_msg}")

        logger.info(f"Successfully generated and normalized quiz with {len(normalized_questions)} questions")
        return quiz_data

    except Exception as e:
        logger.error(f"Quiz generation failed: {str(e)}")
        return {
            'error': str(e),
            'fallback_quiz': create_fallback_quiz(num_questions, topics, course_id, chapter_id)
        }

    

@retry_on_failure(max_retries=2)
def evaluate_quiz(quiz_data: Dict[str, Any], user_answers: Dict[str, str]) -> Dict[str, Any]:
    """Evaluate quiz answers using CrewAI"""
    try:
        manager = AIWorkflowManager()
        llm = manager._create_llm(temperature=0.3, max_tokens=2000)
        
        if not llm:
            raise Exception("Failed to create LLM instance")
        
        # Agent: Answer Evaluator
        evaluator = Agent(
            role="Quiz Answer Evaluator",
            goal="Accurately evaluate user answers against correct answers",
            backstory="You are an impartial grader who compares user responses to correct answers and provides detailed feedback.",
            llm=llm,
            verbose=True
        )
        
        # Agent: Performance Analyzer
        analyzer = Agent(
            role="Performance Analyzer",
            goal="Analyze overall performance and identify patterns",
            backstory="You are a learning analytics expert who identifies strengths, weaknesses, and provides insights from quiz results.",
            llm=llm,
            verbose=True
        )
        
        # Task 1: Evaluate Individual Answers
        evaluate_answers_task = Task(
            description=f"""
            For each question:
            - Compare user answer to correct answer
            - Determine if correct (exact match for MCQ)
            - Provide explanation for why correct/incorrect
            - Suggest improvements if wrong
            
            Quiz data: {json.dumps(quiz_data)}
            User answers: {json.dumps(user_answers)}
            
            Output JSON with question_details list.
            """,
            agent=evaluator,
            expected_output="JSON with evaluated answers"
        )
        
        # Task 2: Analyze Performance
        analyze_task = Task(
            description="""
            From evaluated answers:
            - Calculate score/percentage
            - Analyze by topic/difficulty
            - Identify strongest/weakest areas
            - Generate performance level and message
            """,
            agent=analyzer,
            context=[evaluate_answers_task],
            expected_output="JSON with overall evaluation metrics"
        )
        
        # Create Crew
        eval_crew = Crew(
            agents=[evaluator, analyzer],
            tasks=[evaluate_answers_task, analyze_task],
            verbose=True
        )
        
        result = eval_crew.kickoff()
        
        try:
            eval_json = json.loads(result)
            eval_json['evaluation_type'] = 'ai_enhanced'
            return eval_json
        except:
            raise
        
    except Exception as e:
        logger.error(f"Quiz evaluation failed: {str(e)}")
        return {'error': str(e)}


@retry_on_failure(max_retries=2)
def generate_feedback(profile: Dict[str, Any], evaluation: Dict[str, Any]) -> Dict[str, Any]:
    """Generate comprehensive personalized feedback using CrewAI with resources and learning paths"""
    try:
        manager = AIWorkflowManager()
        llm = manager._create_llm(temperature=0.5, max_tokens=3000)  # Increased token limit
        
        if not llm:
            raise Exception("Failed to create LLM instance")
        
        # Enhanced Agent: Feedback Generator
        feedback_generator = Agent(
            role="Learning Feedback Specialist",
            goal="Provide constructive, comprehensive personalized feedback based on quiz performance",
            backstory="""You are an experienced educator who gives motivating feedback tailored to the learner's profile and performance. 
            You identify strengths, areas for improvement, and provide specific, actionable insights to help learners grow.""",
            llm=llm,
            verbose=True
        )
        
        # Enhanced Agent: Resource Curator
        resource_curator = Agent(
            role="Educational Resource Curator",
            goal="Recommend specific learning resources and study materials based on performance analysis",
            backstory="""You are a learning resource specialist who curates educational materials. 
            You recommend specific books, articles, videos, practice exercises, and study tools tailored to individual learning needs.""",
            llm=llm,
            verbose=True
        )
        
        # Enhanced Agent: Learning Path Designer
        learning_path_designer = Agent(
            role="Personalized Learning Path Designer",
            goal="Create customized learning paths and next steps based on performance and profile",
            backstory="""You are a learning pathway expert who designs personalized educational journeys. 
            You create step-by-step learning plans, prioritize activities, and suggest optimal learning sequences.""",
            llm=llm,
            verbose=True
        )
        
        # Task 1: Generate Core Feedback
        feedback_task = Task(
            description=f"""
            Analyze the quiz performance and create comprehensive feedback:
            
            User profile: {json.dumps(profile)}
            Quiz evaluation: {json.dumps(evaluation)}
            
            Provide detailed feedback including:
            1. Overall performance message
            2. Specific strengths demonstrated (list format)
            3. Areas needing improvement (list format) 
            4. Key insights and observations
            5. Motivational message appropriate to performance level
            
            Focus on being constructive, specific, and encouraging while being honest about areas needing work.
            Output as JSON with keys: strengths, improvements, insights, overall_message, motivational_message
            """,
            agent=feedback_generator,
            expected_output="JSON with comprehensive feedback elements"
        )
        
        # Task 2: Curate Learning Resources
        resource_task = Task(
            description=f"""
            Based on the performance analysis, recommend specific learning resources:
            
            Performance data: {json.dumps(evaluation)}
            
            For each weak area identified, suggest 2-3 specific resources including:
            - Resource title and description
            - Resource type (documentation, video, tutorial, article, book, practice, quiz)
            - Estimated time to complete
            - Why this resource is helpful for this specific weakness
            
            Also suggest resources for:
            - General reinforcement of strong areas
            - Overall skill development
            - Practice materials
            
            Output as JSON with 'resources' key containing list of resource objects:
            {{"title": "", "description": "", "type": "", "estimated_time": "", "reason": ""}}
            """,
            agent=resource_curator,
            context=[feedback_task],
            expected_output="JSON with resources list"
        )
        
        # Task 3: Design Learning Path
        learning_path_task = Task(
            description=f"""
            Create a personalized learning path based on performance analysis:
            
            Performance: {json.dumps(evaluation)}
            Feedback: Use context from previous tasks
            
            Design a learning path with:
            1. Immediate next steps (1-3 actions to take right away)
            2. Short-term learning path (3-5 steps for next 1-2 weeks)  
            3. Long-term development suggestions (ongoing improvement activities)
            
            For each step, include:
            - Clear action/activity description
            - Priority level (high, medium, low)
            - Estimated time commitment
            - Expected outcome/benefit
            
            Also provide study tips and learning strategies specific to identified needs.
            
            Output as JSON with keys: next_steps, learning_path, study_tips
            Each step should be an object: {{"title": "", "description": "", "priority": "", "estimated_time": "", "benefit": ""}}
            """,
            agent=learning_path_designer,
            context=[feedback_task, resource_task],
            expected_output="JSON with learning path and next steps"
        )
        
        # Create Enhanced Crew
        feedback_crew = Crew(
            agents=[feedback_generator, resource_curator, learning_path_designer],
            tasks=[feedback_task, resource_task, learning_path_task],
            verbose=True
        )
        
        result = feedback_crew.kickoff()

        # Handle CrewOutput safely
        if hasattr(result, "final_output"):
            output_str = result.final_output
        else:
            output_str = str(result)

        # Parse the result
        try:
            if isinstance(output_str, dict):
                feedback_data = output_str
            else:
                # Clean and parse JSON
                cleaned_output = clean_json_string(output_str)
                feedback_data = json.loads(cleaned_output)
            
            # Ensure all required fields are present
            feedback_data.setdefault('strengths', ['Demonstrated understanding of concepts'])
            feedback_data.setdefault('improvements', ['Continue practicing to strengthen skills'])
            feedback_data.setdefault('recommendations', feedback_data.get('improvements', []))
            feedback_data.setdefault('insights', 'You are making progress in your learning journey.')
            feedback_data.setdefault('resources', [])
            feedback_data.setdefault('learning_path', [])
            feedback_data.setdefault('next_steps', [])
            feedback_data.setdefault('study_tips', [])
            
            # Add metadata
            feedback_data['feedback_type'] = 'ai_comprehensive'
            feedback_data['generated_at'] = datetime.now().isoformat()
            
            logger.info("Comprehensive AI feedback generated successfully")
            return feedback_data
            
        except Exception as parse_error:
            logger.error(f"Could not parse comprehensive feedback: {parse_error}")
            raise Exception(f"Failed to parse AI feedback: {parse_error}")
        
    except Exception as e:
        logger.error(f"Comprehensive feedback generation failed: {str(e)}")
        return {'error': str(e)}


def clean_json_string(json_string: str) -> str:
    """Enhanced JSON cleaning function for complex AI outputs"""
    if not json_string:
        return json_string

    # Remove markdown code fences
    json_string = re.sub(r'```(?:json)?\n?([\s\S]*?)\n?```', r'\1', json_string)
    
    # Extract JSON objects/arrays - look for the largest valid JSON structure
    json_patterns = [
        r'\{[\s\S]*\}',  # Object
        r'\[[\s\S]*\]'   # Array
    ]
    
    for pattern in json_patterns:
        matches = list(re.finditer(pattern, json_string, re.DOTALL))
        if matches:
            # Get the largest match (most likely to be complete)
            largest_match = max(matches, key=lambda m: len(m.group(0)))
            json_string = largest_match.group(0)
            break
    
    # Clean up common JSON issues
    json_string = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', json_string)  # Remove control chars
    json_string = re.sub(r',\s*([\]}])', r'\1', json_string)  # Remove trailing commas
    json_string = re.sub(r'([{,]\s*)([a-zA-Z_][a-zA-Z0-9_]*)\s*:', r'\1"\2":', json_string)  # Quote unquoted keys
    json_string = json_string.strip()
    
    # Validate JSON
    try:
        json.loads(json_string)
        return json_string
    except json.JSONDecodeError as e:
        logger.error(f"JSON validation failed after cleaning: {str(e)}")
        return json_string  # Return as-is and let calling function handle


# Enhanced resource and learning path integration for AI tasks
def get_performance_context(evaluation: Dict[str, Any]) -> str:
    """Generate context string for AI agents"""
    percentage = evaluation.get('percentage', 0)
    topics_breakdown = evaluation.get('topics_breakdown', {})
    
    context = f"Overall Score: {percentage}%\n"
    
    if topics_breakdown:
        context += "Topic Performance:\n"
        for topic, data in topics_breakdown.items():
            if isinstance(data, dict):
                context += f"- {topic}: {data.get('percentage', 0)}% ({data.get('correct', 0)}/{data.get('total', 0)})\n"
    
    # Identify strengths and weaknesses
    strong_topics = [topic for topic, data in topics_breakdown.items() 
                     if isinstance(data, dict) and data.get('percentage', 0) >= 80]
    weak_topics = [topic for topic, data in topics_breakdown.items() 
                   if isinstance(data, dict) and data.get('percentage', 0) < 70]
    
    if strong_topics:
        context += f"\nStrong Areas: {', '.join(strong_topics)}"
    if weak_topics:
        context += f"\nWeak Areas: {', '.join(weak_topics)}"
    
    return context


def create_fallback_quiz(num_questions: int, topics: List[str], course_id: str, chapter_id: str) -> Dict[str, Any]:
    """Create fallback template-based quiz with consistent format"""
    questions = []
    available_topics = topics or ['General']
    
    for i in range(num_questions):
        topic_idx = i % len(available_topics)
        
        # Sample options without letter prefixes
        sample_options = [
            "Basic concept explanation",
            "Advanced implementation detail", 
            "Common misconception",
            "Related but incorrect concept"
        ]
        
        question = {
            "id": f"fallback_q{i+1}",
            "type": "multiple_choice",
            "difficulty": "medium",
            "topic": available_topics[topic_idx],
            "text": f"What is a basic concept in {available_topics[topic_idx]}?",
            "options": sample_options,
            "correct_answer": sample_options[0],  # First option is correct
            "explanation": f"This is a basic explanation for the concept in {available_topics[topic_idx]}."
        }
        questions.append(question)
    
    return {
        "questions": questions,
        "metadata": {
            "generation_method": "fallback_template",
            "timestamp": datetime.now().isoformat()
        }
    }


def normalize_quiz_questions(questions: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Normalize quiz questions to ensure consistent answer format
    This fixes the core issue where correct_answer includes prefixes like "A. " but options don't
    """
    normalized_questions = []
    
    for i, q in enumerate(questions):
        question_id = q.get('id', f'q{i+1}')
        question_text = q.get('Question text', q.get('Question', q.get('text', f"Question {i+1}")))
        topic = q.get('Topic', q.get('topic', 'General'))
        difficulty = q.get('Difficulty', q.get('difficulty', 'intermediate'))
        options = q.get('Options', q.get('options', []))
        correct_answer = q.get('Correct_answer', q.get('correct_answer', ''))
        explanation = q.get('Explanation', q.get('explanation', ''))
        
        # Clean and validate options
        if not options or len(options) != 4:
            logger.warning(f"Invalid options for question {question_id}: {options}")
            continue
            
        # Normalize options - remove any letter prefixes and clean whitespace
        normalized_options = []
        for option in options:
            if isinstance(option, str):
                # Remove prefixes like "A. ", "B. ", etc.
                cleaned_option = re.sub(r'^[A-Da-d]\.\s*', '', option.strip())
                normalized_options.append(cleaned_option)
            else:
                logger.warning(f"Non-string option in question {question_id}: {option}")
                normalized_options.append(str(option).strip())
        
        # Normalize correct answer to match option format
        if isinstance(correct_answer, str):
            # Handle format like "A. Option text" or just "A"
            if re.match(r'^[A-Da-d]\.?\s*', correct_answer):
                # Extract the letter (A, B, C, D)
                letter_match = re.match(r'^([A-Da-d])\.?\s*(.*)', correct_answer)
                if letter_match:
                    letter = letter_match.group(1).upper()
                    answer_text = letter_match.group(2).strip()
                    
                    # Map letter to index
                    letter_to_index = {'A': 0, 'B': 1, 'C': 2, 'D': 3}
                    if letter in letter_to_index:
                        option_index = letter_to_index[letter]
                        if 0 <= option_index < len(normalized_options):
                            # Use the actual option text as correct answer
                            normalized_correct_answer = normalized_options[option_index]
                        else:
                            logger.warning(f"Invalid option index {option_index} for question {question_id}")
                            normalized_correct_answer = answer_text if answer_text else normalized_options[0]
                    else:
                        normalized_correct_answer = answer_text if answer_text else normalized_options[0]
                else:
                    normalized_correct_answer = correct_answer.strip()
            else:
                # Clean the correct answer the same way as options
                normalized_correct_answer = re.sub(r'^[A-Da-d]\.\s*', '', correct_answer.strip())
        else:
            normalized_correct_answer = str(correct_answer).strip()
        
        # Final validation - ensure correct answer exists in options
        if normalized_correct_answer not in normalized_options:
            logger.warning(f"Correct answer '{normalized_correct_answer}' not found in options {normalized_options}")
            # Try to find the best match
            for opt in normalized_options:
                if opt.lower() == normalized_correct_answer.lower():
                    normalized_correct_answer = opt
                    break
            else:
                # If still no match, use the first option as fallback
                logger.warning(f"Using first option as fallback for question {question_id}")
                normalized_correct_answer = normalized_options[0]
        
        # Create normalized question
        normalized_question = {
            'id': question_id,
            'type': 'multiple_choice',
            'text': question_text,
            'topic': topic,
            'difficulty': difficulty,
            'options': normalized_options,
            'correct_answer': normalized_correct_answer,
            'explanation': explanation
        }
        
        normalized_questions.append(normalized_question)
        logger.debug(f"Normalized question {question_id}: options={normalized_options}, correct={normalized_correct_answer}")
    
    return normalized_questions



def validate_quiz_questions(quiz_data: Dict[str, Any]) -> Tuple[bool, str]:
    """Enhanced validation with better error reporting"""
    if not isinstance(quiz_data, dict) or 'questions' not in quiz_data:
        return False, "Invalid quiz data structure - missing 'questions' key"
    
    questions = quiz_data['questions']
    if not isinstance(questions, list) or len(questions) == 0:
        return False, "No questions found in quiz data"
    
    for i, q in enumerate(questions):
        question_id = q.get('id', f'question_{i}')
        
        # Check required fields
        required_fields = ['id', 'text', 'options', 'correct_answer', 'explanation']
        missing_fields = [field for field in required_fields if field not in q]
        if missing_fields:
            return False, f"Question {question_id} missing required fields: {missing_fields}"
        
        # Validate options
        options = q['options']
        if not isinstance(options, list) or len(options) != 4:
            return False, f"Question {question_id} must have exactly 4 options, found {len(options) if isinstance(options, list) else 'non-list'}"
        
        # Check for empty options
        empty_options = [i for i, opt in enumerate(options) if not opt or not str(opt).strip()]
        if empty_options:
            return False, f"Question {question_id} has empty options at positions: {empty_options}"
        
        # Validate correct answer
        correct_answer = q['correct_answer']
        if not correct_answer or not str(correct_answer).strip():
            return False, f"Question {question_id} has empty correct answer"
        
        # Check if correct answer exists in options
        if correct_answer not in options:
            return False, f"Question {question_id}: correct answer '{correct_answer}' not found in options {options}"
        
        # Validate text fields
        if not q['text'] or not str(q['text']).strip():
            return False, f"Question {question_id} has empty question text"
    
    return True, "Quiz validation passed"



# Additional utility functions

def get_quiz_statistics(quiz_results: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate statistics from multiple quiz attempts"""
    if not quiz_results:
        return {"error": "No quiz results available"}
    
    try:
        scores = [result.get('percentage', 0) for result in quiz_results]
        
        stats = {
            'total_attempts': len(quiz_results),
            'average_score': sum(scores) / len(scores),
            'best_score': max(scores),
            'worst_score': min(scores),
            'improvement_trend': 'improving' if len(scores) > 1 and scores[-1] > scores[0] else 'stable',
            'pass_rate': len([s for s in scores if s >= 70]) / len(scores) * 100,
            'last_attempt_date': quiz_results[-1].get('timestamp', 'Unknown')
        }
        
        return stats
    
    except Exception as e:
        logger.error(f"Error generating quiz statistics: {str(e)}")
        return {"error": f"Failed to generate statistics: {str(e)}"}


def validate_user_answers(user_answers: Dict[str, str], quiz_data: Dict[str, Any]) -> Tuple[bool, str]:
    """Validate user answers format and completeness"""
    if not isinstance(user_answers, dict):
        return False, "User answers must be a dictionary"
    
    if not quiz_data or 'questions' not in quiz_data:
        return False, "Invalid quiz data"
    
    questions = quiz_data['questions']
    expected_question_ids = {q.get('id') for q in questions if q.get('id')}
    
    if not expected_question_ids:
        return False, "No valid question IDs found in quiz"
    
    # Check if all questions are answered
    answered_questions = set(user_answers.keys())
    missing_answers = expected_question_ids - answered_questions
    
    if missing_answers:
        return False, f"Missing answers for questions: {list(missing_answers)}"
    
    # Validate answer format
    for q_id, answer in user_answers.items():
        if not isinstance(answer, str):
            return False, f"Answer for question {q_id} must be a string"
        
        if not answer.strip():
            return False, f"Empty answer for question {q_id}"
    
    return True, "Validation passed"


# Export the main functions
__all__ = [
    'generate_quiz',
    'evaluate_quiz', 
    'generate_feedback',
    'validate_quiz_questions',
    'validate_user_answers',
    'get_quiz_statistics',
    'create_fallback_quiz',
    'AIWorkflowManager'
]