# quiz.py - COMPLETELY FIXED AI-Powered Quiz Component
"""
Quiz Component with Fixed AI Integration and Submission
All issues resolved for professional learning platform experience
"""

import dash
import re
from dash import dcc, html, callback, Input, Output, State, ALL, MATCH, ctx
import dash_bootstrap_components as dbc
from database.database import DatabaseManager
from ai_workflow import (
    generate_quiz, 
    evaluate_quiz, 
    generate_feedback,
    validate_quiz_questions,
    validate_user_answers,
    create_fallback_quiz,
    AIWorkflowManager
)
from components.feedback import create_quiz_results_dashboard, create_comprehensive_quiz_results
from components.feedback import generate_fallback_feedback
from components.notifications import create_toast_notification
from components.chapter import get_chapter_content_with_validation, parse_enhanced_content
import json
import sqlite3
from datetime import datetime
import uuid
import markdown
import traceback
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_quiz_page(chapter_id, user_data):
    """Create AI-powered quiz page with enhanced error handling and validation"""
    if not user_data:
        return html.Div("Please log in to access quizzes", className="container-fluid")
    
    db = DatabaseManager()
    user_id = user_data['user_id']
    
    try:
        # Parse chapter identifier
        course_id, chapter_num = parse_chapter_identifier(chapter_id)
        if not course_id or not chapter_num:
            return create_quiz_not_found("Invalid chapter format")
        
        # Fetch course and chapter data
        course_data, chapter = get_course_chapter_data(db, course_id, chapter_num)
        if not course_data or not chapter:
            return create_quiz_not_found("Course or chapter not found")
        
        course_title = course_data.get('title', 'Unknown Course')
        
        # Check prerequisites with enhanced validation
        prerequisites_met, error_msg = check_quiz_prerequisites(
            db, user_id, course_id, chapter_num, course_data, chapter
        )
        
        if not prerequisites_met:
            if "locked" in error_msg.lower():
                return create_locked_quiz_page(course_title, chapter, course_id, error_msg)
            else:
                return create_prerequisite_error_page(course_title, chapter, course_id, error_msg)
        
        # Get quiz history and existing quiz
        quiz_history = db.get_quiz_history(user_id) or []
        chapter_quiz_results = [
            q for q in quiz_history 
            if q.get('course_id') == course_id and q.get('chapter_id') == chapter_num
        ]
        
        # Check for existing stored quiz
        existing_quiz = db.get_stored_quiz(user_id, course_id, chapter_num)
        
        return create_enhanced_quiz_interface(
            course_id, course_title, chapter, user_data, 
            chapter_quiz_results, existing_quiz
        )
        
    except Exception as e:
        logger.error(f"Error creating quiz page for {chapter_id}: {str(e)}")
        logger.error(traceback.format_exc())
        return create_quiz_error(f"System error: {str(e)}")


def create_enhanced_quiz_interface(course_id, course_title, chapter, user_data, quiz_history, existing_quiz):
    """Create enhanced quiz interface with proper state management - FIXED VERSION"""
    chapter_id = chapter['id']
    chapter_key = f"{course_id}_{chapter_id}"
    
    # Get most recent quiz attempt
    recent_quiz = quiz_history[0] if quiz_history else None
    
    return html.Div([
        # Enhanced data stores with validation
        dcc.Store(
            id={'type': 'quiz-data', 'chapter': chapter_key}, 
            data=existing_quiz if existing_quiz and validate_stored_quiz(existing_quiz) else None
        ),
        dcc.Store(id={'type': 'quiz-answers', 'chapter': chapter_key}, data={}),
        dcc.Store(id={'type': 'quiz-results', 'chapter': chapter_key}, data=None),
        dcc.Store(id={'type': 'quiz-status', 'chapter': chapter_key}, data='initial'),
        dcc.Store(id={'type': 'generation-progress', 'chapter': chapter_key}, data=None),
        dcc.Store(id={'type': 'course-chapter-info', 'chapter': chapter_key}, data={
            'course_id': course_id,
            'chapter_id': chapter_id,
            'course_title': course_title,
            'chapter_title': chapter.get('title', 'Untitled Chapter'),
            'topics': chapter.get('topics', []),
            'difficulty': chapter.get('difficulty', 'intermediate')
        }),
        
        # Enhanced header with navigation
        create_quiz_header(course_title, chapter, chapter_key),
        
        # AI System Status Check
        create_ai_status_section(chapter_key),
        
        # Content readiness check section
        create_content_readiness_section(course_id, chapter_id, chapter_key),
        
        # Quiz history section
        create_enhanced_quiz_history_section(recent_quiz, chapter_key) if recent_quiz else html.Div(),
        
        # Main quiz content area
        html.Div([
            create_quiz_start_section(chapter_key, chapter) if not existing_quiz or not validate_stored_quiz(existing_quiz)
            else create_quiz_display(existing_quiz, chapter_key)
        ], id={'type': 'quiz-main-content', 'chapter': chapter_key}),
        
        # Enhanced loading indicator with progress
        create_generation_loading_indicator(chapter_key),
        
        # Notification container
        html.Div(id={'type': 'quiz-notifications', 'chapter': chapter_key})
        
    ], className="container-fluid quiz-page", style={
        'backgroundColor': '#f8fafc', 
        'minHeight': '100vh',
        'paddingBottom': '2rem'
    })


def create_ai_status_section(chapter_key):
    """Create AI system status section to show if AI is available"""
    try:
        ai_manager = AIWorkflowManager()
        
        if ai_manager.connection_verified and ai_manager.available_model:
            return html.Div([
                dbc.Alert([
                    html.I(className="fas fa-robot me-2", style={'color': '#10b981'}),
                    html.Strong("AI System Ready: "),
                    f"Connected to {ai_manager.available_model}. Personalized quiz generation available!"
                ], color="success", className="mb-4")
            ])
        else:
            return html.Div([
                dbc.Alert([
                    html.I(className="fas fa-exclamation-triangle me-2", style={'color': '#f59e0b'}),
                    html.Strong("AI System Offline: "),
                    "Using template-based quiz generation. Quiz will still work normally."
                ], color="warning", className="mb-4")
            ])
    except Exception as e:
        logger.error(f"Error checking AI status: {str(e)}")
        return html.Div([
            dbc.Alert([
                html.I(className="fas fa-info-circle me-2", style={'color': '#6366f1'}),
                html.Strong("System Status: "),
                "Quiz generation system ready."
            ], color="info", className="mb-4")
        ])


def create_quiz_display(quiz_data, chapter_key):
    """ENHANCED UI: Quiz display with modern, polished styling - LOGIC UNCHANGED"""
    if not quiz_data or 'questions' not in quiz_data:
        return create_quiz_error("No quiz data available")
   
    questions = quiz_data.get('questions', [])
    if not questions:
        return create_quiz_error("No questions available in quiz")
   
    # Validate quiz structure
    is_valid, error_msg = validate_quiz_questions(quiz_data)
    if not is_valid:
        logger.error(f"Invalid quiz structure: {error_msg}")
        return create_quiz_error(f"Quiz validation failed: {error_msg}")
   
    question_components = []
    for i, q in enumerate(questions):
        question_id = q.get('id', f'q{i+1}')
        question_text = q.get('text', 'Question text missing')
        options = q.get('options', [])
        topic = q.get('topic', 'General')
       
        if not options or len(options) != 4:
            logger.warning(f"Invalid options for question {question_id}")
            continue
           
        question_components.append(
            html.Div([
                # Enhanced Question Card with modern styling
                html.Div([
                    # Question header with improved badges
                    html.Div([
                        html.Span(f"Question {i+1}",
                                  className="question-number-badge me-3"),
                        html.Span(topic,
                                  className="topic-badge")
                    ], className="question-header-badges mb-4"),
                   
                    # Enhanced Question text
                    html.H5(question_text, className="question-text-enhanced mb-4"),
                   
                    # ENHANCED: Custom styled answer options with better visual appeal
                    html.Div([
                        dcc.RadioItems(
                            id={
                                'type': 'quiz-answer',
                                'chapter': chapter_key,
                                'question': question_id
                            },
                            options=[
                                {
                                    'label': html.Div([
                                        html.Div([
                                            html.Span(chr(65+idx), className="option-letter"),
                                            html.Span(opt, className="option-text")
                                        ], className="option-content")
                                    ], className="modern-option-container"),
                                    'value': opt
                                } for idx, opt in enumerate(options)
                            ],
                            className="modern-quiz-options",
                            value=None,
                            inputStyle={"display": "none"},  # Hide default radio button
                            labelStyle={"display": "block", "marginBottom": "12px", "cursor": "pointer"}
                        )
                    ], className="options-wrapper mb-4"),
                    
                    # Enhanced question status indicator
                    html.Div(
                        id={
                            'type': 'question-status',
                            'chapter': chapter_key,
                            'question': question_id
                        },
                        className="question-status-enhanced"
                    )
                ], className="modern-question-card")
            ], className="question-wrapper mb-4")
        )
   
    return html.Div([
        # SAME LOGIC: Store for tracking all answers in one place
        dcc.Store(
            id={'type': 'quiz-answer-store', 'chapter': chapter_key},
            data={}
        ),
        
        html.Div(question_components, className="quiz-questions"),
       
        # Enhanced progress indicator
        html.Div([
            html.I(className="fas fa-tasks me-2"),
            html.Span("0", id={'type': 'answered-count', 'chapter': chapter_key}, 
                     className="progress-count-number"),
            f" of {len(questions)} questions answered"
        ], className="progress-counter-enhanced"),
       
        # Reset confirmation area (same logic)
        html.Div(id={'type': 'reset-confirmation', 'chapter': chapter_key}, className="text-center mb-3"),
       
        # Enhanced action buttons with modern styling
        html.Div([
            dbc.Button([
                html.I(className="fas fa-undo me-2"),
                "Reset Answers"
            ],
            id={'type': 'reset-quiz-btn', 'chapter': chapter_key},
            className="enhanced-reset-btn me-3"
            ),
           
            dbc.Button([
                html.I(className="fas fa-check-circle me-2"),
                "Submit Quiz"
            ],
            id={'type': 'submit-quiz-btn', 'chapter': chapter_key},
            className="enhanced-submit-btn",
            disabled=True  # Initially disabled (same logic)
            )
        ], className="d-flex justify-content-end mt-4")
    ], className="quiz-form p-4")

@callback(
    Output({'type': 'question-status', 'chapter': MATCH, 'question': MATCH}, 'children'),
    Input({'type': 'quiz-answer', 'chapter': MATCH, 'question': MATCH}, 'value'),
    State({'type': 'quiz-answer', 'chapter': MATCH, 'question': MATCH}, 'id'),
    prevent_initial_call=True
)
def update_question_status(selected_value, answer_id):
    """Update the status indicator for a specific question"""
    if not answer_id:
        return ""
    
    status_indicator = html.Div([
        html.I(className="fas fa-check-circle text-success me-1"),
        "Answered"
    ]) if selected_value else html.Div([
        html.I(className="fas fa-circle text-muted me-1"),
        "Not answered"
    ])
    
    logger.debug(f"Question status updated for {answer_id['question']}: {'Answered' if selected_value else 'Not answered'}")
    return status_indicator


@callback(
    Output({'type': 'quiz-answer-store', 'chapter': MATCH}, 'data'),
    Input({'type': 'quiz-answer', 'chapter': MATCH, 'question': ALL}, 'value'),
    State({'type': 'quiz-answer', 'chapter': MATCH, 'question': ALL}, 'id'),
    State({'type': 'quiz-answer-store', 'chapter': MATCH}, 'data'),
    prevent_initial_call=True
)
def update_answer_store(answer_values, answer_ids, current_answers):
    """Update the quiz answer store with all answers for the chapter"""
    if not answer_ids or not answer_values:
        return dash.no_update
    
    current_answers = current_answers or {}
    
    # Update answers based on input values
    for answer_id, value in zip(answer_ids, answer_values):
        question_id = answer_id['question']
        if value:
            current_answers[question_id] = value
        else:
            current_answers.pop(question_id, None)  # Remove if deselected
    
    logger.debug(f"Answer store updated: {current_answers}")
    return current_answers



'''
@callback(
    [Output({'type': 'quiz-main-content', 'chapter': MATCH}, 'children', allow_duplicate=True),
     Output({'type': 'reset-confirmation', 'chapter': MATCH}, 'children')],
    Input({'type': 'reset-quiz-btn', 'chapter': MATCH}, 'n_clicks'),
    [State({'type': 'quiz-data', 'chapter': MATCH}, 'data'),
     State({'type': 'course-chapter-info', 'chapter': MATCH}, 'data')],
    prevent_initial_call=True
)
def reset_entire_quiz(n_clicks, quiz_data, chapter_info):
    """Reset the entire quiz by regenerating the display component"""
    if not n_clicks or not quiz_data or not chapter_info:
        return dash.no_update, ""
    
    chapter_key = f"{chapter_info['course_id']}_{chapter_info['chapter_id']}"
    
    # Regenerate the quiz display with fresh RadioItems (all values will be None)
    reset_quiz = create_quiz_display(quiz_data, chapter_key)
    
    # Show confirmation message
    confirmation = dbc.Alert([
        html.I(className="fas fa-check-circle me-2"),
        "Quiz reset successfully! All answers cleared."
    ], color="info", dismissable=True, duration=3000, className="mt-2")
    
    return reset_quiz, confirmation
'''


@callback(
    [
        Output({'type': 'quiz-answer', 'chapter': MATCH, 'question': ALL}, 'value'),
        Output({'type': 'quiz-answer-store', 'chapter': MATCH}, 'data', allow_duplicate=True),
        Output({'type': 'reset-confirmation', 'chapter': MATCH}, 'children'),
        Output({'type': 'quiz-main-content', 'chapter': MATCH}, 'children', allow_duplicate=True)
    ],
    Input({'type': 'reset-quiz-btn', 'chapter': MATCH}, 'n_clicks'),
    [
        State({'type': 'quiz-answer', 'chapter': MATCH, 'question': ALL}, 'id'),
        State({'type': 'quiz-data', 'chapter': MATCH}, 'data'),
        State({'type': 'course-chapter-info', 'chapter': MATCH}, 'data')
    ],
    prevent_initial_call=True
)
def reset_quiz(n_clicks, answer_ids, quiz_data, chapter_info):
    """Reset all quiz answers, clear store, and regenerate quiz display"""
    if not n_clicks or not answer_ids or not quiz_data or not chapter_info:
        # Return a list of None for quiz-answer values, matching the number of questions
        return [None] * len(answer_ids), dash.no_update, "", dash.no_update

    # Clear all RadioItems values
    reset_values = [None] * len(answer_ids)
    
    # Clear the answer store
    empty_store = {}
    
    # Show confirmation message
    confirmation = dbc.Alert([
        html.I(className="fas fa-check-circle me-2"),
        "Quiz reset successfully! All answers cleared."
    ], color="info", dismissable=True, duration=3000, className="mt-2")
    
    # Regenerate the quiz display with fresh RadioItems
    chapter_key = f"{chapter_info['course_id']}_{chapter_info['chapter_id']}"
    reset_quiz = create_quiz_display(quiz_data, chapter_key)
    
    logger.info("Quiz fully reset: answers cleared and display regenerated")
    
    return reset_values, empty_store, confirmation, reset_quiz


# FIXED: Quiz generation callback with proper error handling
@callback(
    [Output({'type': 'quiz-main-content', 'chapter': MATCH}, 'children'),
     Output({'type': 'quiz-data', 'chapter': MATCH}, 'data'),
     Output({'type': 'quiz-loading', 'chapter': MATCH}, 'style'),
     Output({'type': 'quiz-status', 'chapter': MATCH}, 'data'),
     Output({'type': 'quiz-notifications', 'chapter': MATCH}, 'children')],
    Input({'type': 'generate-quiz-btn', 'chapter': MATCH}, 'n_clicks'),
    [State('user-session', 'data'),
     State({'type': 'course-chapter-info', 'chapter': MATCH}, 'data'),
     State({'type': 'quiz-data', 'chapter': MATCH}, 'data'),
     State({'type': 'quiz-status', 'chapter': MATCH}, 'data')],
    prevent_initial_call=True
)

def handle_quiz_generation(n_clicks, user_data, chapter_info, existing_quiz, current_status):
    """Handle quiz generation with robust error handling"""
    
    if not n_clicks or n_clicks < 1:
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update, None
    
    # Validate user session
    if not user_data or 'user_id' not in user_data:
        logger.error("Invalid user session in quiz generation")
        return (
            create_quiz_error("Invalid user session. Please log in again."),
            None,
            {'display': 'none'},
            'error',
            create_toast_notification("Error", "Please log in to generate quiz", "error")
        )
    
    # Validate chapter info
    if not chapter_info or not all(k in chapter_info for k in ['course_id', 'chapter_id']):
        logger.error("Invalid chapter info in quiz generation")
        return (
            create_quiz_error("Invalid chapter information"),
            None,
            {'display': 'none'},
            'error',
            create_toast_notification("Error", "Invalid chapter information", "error")
        )
    
    try:
        logger.info(f"Starting quiz generation for user {user_data['user_id']}")
        
        # Extract data
        course_id = chapter_info['course_id']
        chapter_id = chapter_info['chapter_id']
        user_id = user_data['user_id']
        chapter_key = f"{course_id}_{chapter_id}"
        topics = chapter_info.get('topics', [])
        difficulty = chapter_info.get('difficulty', 'intermediate')
        
        # Show loading state
        loading_display = {'display': 'flex', 'position': 'fixed', 'top': '0', 'left': '0', 
                          'width': '100%', 'height': '100%', 'backgroundColor': 'rgba(0,0,0,0.5)', 
                          'zIndex': '9999', 'justifyContent': 'center', 'alignItems': 'center'}
        
        # Get database connection
        db = DatabaseManager()
        
        # Get and validate chapter content
        try:
            chapter_content, content_error, is_structured = get_chapter_content_with_validation(course_id, chapter_id)
            
            if content_error or not chapter_content:
                logger.warning(f"Content validation failed: {content_error}")
                fallback_quiz = create_fallback_quiz(5, topics or ['General'], course_id, chapter_id)
                db.store_quiz(user_id, course_id, chapter_id, fallback_quiz)
                return (
                    create_quiz_display(fallback_quiz, chapter_key),
                    fallback_quiz,
                    {'display': 'none'},
                    'ready',
                    create_toast_notification("Warning", "Using basic quiz due to content issues", "warning")
                )
            
            # Parse content
            sections = parse_enhanced_content(chapter_content) if is_structured else [{'title': 'Content', 'content': chapter_content[:2000]}]
            
            if not sections:
                logger.warning("Failed to parse chapter content, using fallback")
                fallback_quiz = create_fallback_quiz(5, topics or ['General'], course_id, chapter_id)
                db.store_quiz(user_id, course_id, chapter_id, fallback_quiz)
                return (
                    create_quiz_display(fallback_quiz, chapter_key),
                    fallback_quiz,
                    {'display': 'none'},
                    'ready',
                    create_toast_notification("Warning", "Using basic quiz due to parsing issues", "warning")
                )
            
            # Get user profile
            user_profile = db.get_user_profile(user_id) or {}
            
            # Generate quiz
            logger.info(f"Generating quiz with {len(sections)} content sections")
            quiz_data = generate_quiz(
                profile=user_profile,
                course_id=course_id,
                chapter_id=chapter_id,
                structured_content=sections,
                topics=topics,
                difficulty=difficulty,
                num_questions=5
            )
            logger.info("AI generation attempted")
            
            # Handle generation results
            if 'error' in quiz_data:
                logger.error(f"Quiz generation failed: {quiz_data['error']}")
                fallback = quiz_data.get('fallback_quiz', create_fallback_quiz(5, topics or ['General'], course_id, chapter_id))
                db.store_quiz(user_id, course_id, chapter_id, fallback)
                return (
                    create_quiz_display(fallback, chapter_key),
                    fallback,
                    {'display': 'none'},
                    'ready',
                    create_toast_notification("Warning", "Using simplified quiz due to generation error", "warning")
                )
            
            # Validate quiz
            is_valid, error_msg = validate_quiz_questions(quiz_data)
            if not is_valid:
                logger.error(f"Generated quiz validation failed: {error_msg}")
                fallback_quiz = create_fallback_quiz(5, topics or ['General'], course_id, chapter_id)
                db.store_quiz(user_id, course_id, chapter_id, fallback_quiz)
                return (
                    create_quiz_display(fallback_quiz, chapter_key),
                    fallback_quiz,
                    {'display': 'none'},
                    'ready',
                    create_toast_notification("Warning", "Quiz validation failed, using backup", "warning")
                )
            
            # Ensure valid questions
            if not quiz_data.get('questions') or len(quiz_data['questions']) == 0:
                logger.error("No valid questions in generated quiz")
                fallback_quiz = create_fallback_quiz(5, topics or ['General'], course_id, chapter_id)
                db.store_quiz(user_id, course_id, chapter_id, fallback_quiz)
                return (
                    create_quiz_display(fallback_quiz, chapter_key),
                    fallback_quiz,
                    {'display': 'none'},
                    'ready',
                    create_toast_notification("Warning", "No questions generated, using backup", "warning")
                )
            
            # Store quiz
            db.store_quiz(user_id, course_id, chapter_id, quiz_data)
            logger.info(f"Quiz stored successfully for {course_id}/{chapter_id}")
            
            # Return success
            generation_method = quiz_data.get('metadata', {}).get('generation_method', 'unknown')
            message = "AI quiz generated successfully!" if generation_method == 'crewai_groq' else "Quiz generated using templates"
            toast_type = "success" if generation_method == 'crewai_groq' else "info"
            
            return (
                create_quiz_display(quiz_data, chapter_key),
                quiz_data,
                {'display': 'none'},
                'ready',
                create_toast_notification("Success", message, toast_type)
            )
            
        except Exception as content_error:
            logger.error(f"Content processing error: {str(content_error)}")
            fallback_quiz = create_fallback_quiz(5, topics or ['General'], course_id, chapter_id)
            db.store_quiz(user_id, course_id, chapter_id, fallback_quiz)
            return (
                create_quiz_display(fallback_quiz, chapter_key),
                fallback_quiz,
                {'display': 'none'},
                'ready',
                create_toast_notification("Warning", "Content processing failed, using backup quiz", "warning")
            )
        
    except Exception as e:
        logger.error(f"Unexpected error in quiz generation: {str(e)}")
        logger.error(traceback.format_exc())
        fallback_quiz = create_fallback_quiz(5, topics or ['General'], course_id, chapter_id)
        return (
            create_quiz_display(fallback_quiz, chapter_key),
            fallback_quiz,
            {'display': 'none'},
            'ready',
            create_toast_notification("Warning", "System error, using backup quiz", "warning")
        )


# COMPLETELY FIXED: Quiz submission with proper answer collection
@callback(
    [Output({'type': 'quiz-main-content', 'chapter': MATCH}, 'children', allow_duplicate=True),
     Output({'type': 'quiz-results', 'chapter': MATCH}, 'data'),
     Output({'type': 'quiz-notifications', 'chapter': MATCH}, 'children', allow_duplicate=True)],
    Input({'type': 'submit-quiz-btn', 'chapter': MATCH}, 'n_clicks'),
    [State('user-session', 'data'),
     State({'type': 'course-chapter-info', 'chapter': MATCH}, 'data'),
     State({'type': 'quiz-data', 'chapter': MATCH}, 'data'),
     State({'type': 'quiz-answer-store', 'chapter': MATCH}, 'data')],
    prevent_initial_call=True
)
def handle_quiz_submission(n_clicks, user_data, chapter_info, quiz_data, answer_store):
    """FIXED: Enhanced quiz submission with proper user_id passing to feedback"""
    
    if not n_clicks or n_clicks < 1:
        return dash.no_update, dash.no_update, None
    
    if not user_data or 'user_id' not in user_data:
        return dash.no_update, None, create_toast_notification("Error", "Invalid session", "error")
    
    if not quiz_data or 'questions' not in quiz_data:
        return dash.no_update, None, create_toast_notification("Error", "No quiz data", "error")
    
    if not answer_store:
        return dash.no_update, None, create_toast_notification("Error", "No answers provided", "error")
    
    try:
        # FIXED: Extract user_id early and include in all data structures
        user_id = user_data['user_id']
        logger.info(f"Processing quiz submission for user: {user_id}")
        
        # Process answers with proper normalization (existing logic)
        user_answers = answer_store
        correct_count = 0
        detailed_results = []
        
        for question in quiz_data['questions']:
            question_id = question.get('id')
            correct_answer = question.get('correct_answer')
            options = question.get('options', [])
            user_answer = user_answers.get(question_id, '')
            
            # Normalize both answers for comparison
            def normalize_answer(answer):
                if not answer:
                    return ""
                normalized = re.sub(r'^[A-Da-d]\.\s*', '', str(answer).strip())
                return normalized.lower()
            
            user_answer_normalized = normalize_answer(user_answer)
            correct_answer_normalized = normalize_answer(correct_answer)
            
            is_correct = user_answer_normalized == correct_answer_normalized
            
            if is_correct:
                correct_count += 1
            
            # Find answer indices for display
            user_answer_idx = -1
            correct_answer_idx = -1
            
            if user_answer and options:
                try:
                    user_answer_idx = options.index(user_answer)
                except ValueError:
                    for i, opt in enumerate(options):
                        if normalize_answer(opt) == user_answer_normalized:
                            user_answer_idx = i
                            break
            
            if correct_answer and options:
                try:
                    correct_answer_idx = options.index(correct_answer)
                except ValueError:
                    for i, opt in enumerate(options):
                        if normalize_answer(opt) == correct_answer_normalized:
                            correct_answer_idx = i
                            break
            
            detailed_results.append({
                'question': question.get('text', ''),
                'question_id': question_id,
                'options': options,
                'user_answer': user_answer,
                'user_answer_idx': user_answer_idx,
                'user_answer_text': user_answer,
                'correct_answer': correct_answer,
                'correct_answer_idx': correct_answer_idx,
                'correct_answer_text': correct_answer,
                'is_correct': is_correct,
                'explanation': question.get('explanation', ''),
                'topic': question.get('topic', 'General'),
                'difficulty': question.get('difficulty', 'medium')
            })
        
        basic_percentage = (correct_count / len(quiz_data['questions'])) * 100 if quiz_data['questions'] else 0
        
        # Try AI evaluation
        user_profile = DatabaseManager().get_user_profile(user_id) or {}
        
        try:
            logger.info("Attempting AI evaluation...")
            evaluation = evaluate_quiz(quiz_data, user_answers)
            
            if 'error' in evaluation:
                raise Exception(evaluation['error'])
            
            # FIXED: Ensure evaluation has all required fields INCLUDING user_id
            evaluation.update({
                'user_id': user_id,  # CRITICAL: Add user_id here
                'score': correct_count,
                'total': len(quiz_data['questions']),
                'percentage': basic_percentage,
                'user_answers': user_answers,
                'timestamp': datetime.now().isoformat(),
                'evaluation_type': 'ai_enhanced',
                'time_taken': 0,
                'question_details': detailed_results
            })
            logger.info("AI evaluation successful")
            
        except Exception as e:
            logger.warning(f"AI evaluation failed: {str(e)}, falling back to basic evaluation")
            
            # Calculate topic performance
            topic_performance = {}
            for result in detailed_results:
                topic = result['topic']
                if topic not in topic_performance:
                    topic_performance[topic] = {'correct': 0, 'total': 0}
                topic_performance[topic]['total'] += 1
                if result['is_correct']:
                    topic_performance[topic]['correct'] += 1
            
            topics_breakdown = {}
            for topic, stats in topic_performance.items():
                percentage = (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0
                topics_breakdown[topic] = {
                    'correct': stats['correct'],
                    'total': stats['total'],
                    'percentage': percentage
                }
            
            performance_level = 'excellent' if basic_percentage >= 90 else \
                              'very_good' if basic_percentage >= 80 else \
                              'good' if basic_percentage >= 70 else \
                              'fair' if basic_percentage >= 60 else 'needs_improvement'
            
            performance_message = f"You scored {correct_count} out of {len(quiz_data['questions'])} questions correctly ({basic_percentage:.1f}%)."
            
            evaluation = {
                'user_id': user_id,  # CRITICAL: Add user_id here too
                'score': correct_count,
                'total': len(quiz_data['questions']),
                'percentage': basic_percentage,
                'performance_level': performance_level,
                'performance_message': performance_message,
                'topics_breakdown': topics_breakdown,
                'question_details': detailed_results,
                'ai_analysis': performance_message,
                'recommendations': generate_basic_recommendations(basic_percentage),
                'next_steps': generate_basic_next_steps(basic_percentage),
                'user_answers': user_answers,
                'timestamp': datetime.now().isoformat(),
                'evaluation_type': 'basic_fallback',
                'time_taken': 0
            }
        
        # Try AI feedback generation
        try:
            logger.info("Attempting AI feedback generation...")
            feedback = generate_feedback(user_profile, evaluation)
            
            if 'error' in feedback:
                raise Exception(feedback['error'])
            
            # FIXED: Add user_id to feedback as well
            feedback['user_id'] = user_id
            logger.info("AI feedback generation successful")
            
        except Exception as e:
            logger.warning(f"AI feedback failed: {str(e)}, using fallback feedback")
            feedback = generate_fallback_feedback(evaluation)
            feedback['user_id'] = user_id  # Add user_id to fallback too
        
        # Build questions_metadata with proper structure
        questions_metadata = detailed_results
        
        # Determine passed status
        passed = evaluation['percentage'] >= 70
        chapter_key = f"{chapter_info['course_id']}_{chapter_info['chapter_id']}"
        
        # Store results in database
        try:
            db = DatabaseManager()
            db.save_quiz_result(
                user_id=user_id,
                course_id=chapter_info['course_id'],
                chapter_id=chapter_info['chapter_id'],
                score=evaluation['score'],
                total_questions=evaluation['total'],
                percentage=evaluation['percentage'],
                user_answers=user_answers,
                time_taken=evaluation['time_taken']
            )
            logger.info(f"Quiz results stored: {evaluation['score']}/{evaluation['total']}")
        except Exception as e:
            logger.error(f"Failed to store quiz results: {str(e)}")
        
        # FIXED: Create results display with user_id properly included
        results_display = create_comprehensive_quiz_results(
            evaluation,           # quiz_results (contains all quiz data including user_id)
            evaluation,           # evaluation (scoring and analysis with user_id)
            feedback,             # feedback (AI-generated insights with user_id)
            questions_metadata,   # questions_metadata (detailed question data)
            passed,               # passed (boolean)
            chapter_key,          # chapter_key (identifier)
            user_id               # FIXED: Explicitly pass user_id
        )
        
        # Success notification
        notification = create_toast_notification(
            "Quiz Complete!" if passed else "Quiz Submitted",
            f"Score: {evaluation['percentage']:.0f}% ({'Passed' if passed else 'Try again for 70%+'})",
            "success" if passed else "warning"
        )
        
        logger.info(f"Quiz submission completed successfully: {evaluation['percentage']:.1f}%")
        return results_display, evaluation, notification
        
    except Exception as e:
        logger.error(f"Error in quiz submission: {str(e)}")
        logger.error(traceback.format_exc())
        return dash.no_update, None, create_toast_notification("Error", f"Submission failed: {str(e)}", "error")


# FIXED: Answer tracking callback for submit button state
@callback(
    [Output({'type': 'submit-quiz-btn', 'chapter': MATCH}, 'disabled'),
     Output({'type': 'answered-count', 'chapter': MATCH}, 'children')],
    [Input({'type': 'quiz-answer-store', 'chapter': MATCH}, 'data')],
    [State({'type': 'quiz-data', 'chapter': MATCH}, 'data')],
    prevent_initial_call=True
)

def update_quiz_progress(answer_data, quiz_data):
    """FIXED: Update progress counter and submit button state based on answer store"""
    if not quiz_data or 'questions' not in quiz_data:
        return True, "0"
    
    total_questions = len(quiz_data['questions'])
    answer_data = answer_data or {}
    answered_count = len([v for v in answer_data.values() if v and v.strip()])
    
    logger.debug(f"Progress update: {answered_count}/{total_questions} answered")
    
    # Enable submit button when all questions are answered
    submit_disabled = answered_count < total_questions
    
    return submit_disabled, str(answered_count)


'''
@callback(
    [Output({'type': 'quiz-answer', 'chapter': MATCH, 'question': ALL}, 'value'),
     Output({'type': 'quiz-answer-store', 'chapter': MATCH}, 'data', allow_duplicate=True),
     Output({'type': 'reset-confirmation', 'chapter': MATCH}, 'children')],
    Input({'type': 'reset-quiz-btn', 'chapter': MATCH}, 'n_clicks'),
    [State({'type': 'quiz-answer', 'chapter': MATCH, 'question': ALL}, 'id')],
    prevent_initial_call=True
)

def reset_quiz_answers(n_clicks, answer_ids):
    """FIXED: Reset all quiz answers and clear store"""
    if not n_clicks or not answer_ids:
        return dash.no_update, dash.no_update, ""
    
    # Clear all RadioItems values
    reset_values = [None] * len(answer_ids)
    
    # Clear the answer store
    empty_store = {}
    
    # Show confirmation message
    confirmation = dbc.Alert([
        html.I(className="fas fa-check-circle me-2"),
        "Quiz reset successfully! All answers cleared."
    ], color="info", dismissable=True, duration=3000, className="mt-2")
    
    logger.info("Quiz answers reset")
    return reset_values, empty_store, confirmation
'''

# Helper functions (keeping existing ones but with improvements)
def validate_stored_quiz(quiz_data):
    """Validate that stored quiz data is complete and valid"""
    if not quiz_data or not isinstance(quiz_data, dict):
        return False
    
    if 'questions' not in quiz_data:
        return False
    
    questions = quiz_data['questions']
    if not questions or not isinstance(questions, list):
        return False
    
    # Validate each question has required fields
    for q in questions:
        if not isinstance(q, dict):
            return False
        required_fields = ['id', 'text', 'options', 'correct_answer']
        if not all(field in q for field in required_fields):
            return False
        if not q['options'] or len(q['options']) != 4:
            return False
    
    return True


def parse_chapter_identifier(chapter_id):
    """Enhanced parsing for complex course IDs that may contain underscores"""
    if not chapter_id or '_' not in chapter_id:
        return None, None
    
    parts = chapter_id.split('_')
    if len(parts) < 2:
        return None, None
    
    chapter_num = parts[-1]  # Last part is always chapter ID
    course_id = '_'.join(parts[:-1])  # Everything else is course ID
    
    return course_id, chapter_num


def get_course_chapter_data(db, course_id, chapter_num):
    """Get course and chapter data with proper error handling"""
    try:
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            course = cursor.fetchone()
            
            if not course:
                return None, None
                
            course_title, course_data_str = course
            try:
                course_data = json.loads(course_data_str)
                course_data['title'] = course_title
            except json.JSONDecodeError as e:
                logger.error(f"JSON decode error for course {course_id}: {str(e)}")
                return None, None
            
            # Find the specific chapter
            chapter = next((ch for ch in course_data['chapters'] if ch['id'] == chapter_num), None)
            return course_data, chapter
            
    except Exception as e:
        logger.error(f"Database error getting course/chapter data: {str(e)}")
        return None, None


def check_quiz_prerequisites(db, user_id, course_id, chapter_num, course_data, chapter):
    """Enhanced prerequisite checking with detailed feedback"""
    try:
        # Get user progress
        progress = db.get_user_progress(user_id) or {}
        chapter_progress = progress.get(course_id, {}).get(chapter_num, {})
        
        # Check if chapter is unlocked
        is_unlocked = chapter_progress.get('is_unlocked', chapter.get('unlocked', False))
        
        # First chapter is always unlocked
        chapters = course_data.get('chapters', [])
        if chapters and chapter_num == chapters[0]['id']:
            is_unlocked = True
        
        if not is_unlocked:
            return False, "Chapter is locked. Complete previous chapters first."
        
        # Check if all topics are completed
        topics = chapter.get('topics', [])
        completed_topics = chapter_progress.get('completed_topics', [])
        
        if topics:
            missing_topics = [topic for topic in topics if topic not in completed_topics]
            if missing_topics:
                return False, f"Complete these topics first: {', '.join(missing_topics[:3])}"
        
        # Content validation
        try:
            chapter_content, content_error, is_structured = get_chapter_content_with_validation(course_id, chapter_num)
            if content_error or not chapter_content:
                # Allow quiz generation but warn about content issues
                logger.warning(f"Content issues detected: {content_error}")
        except Exception as e:
            logger.warning(f"Content validation warning: {str(e)}")
        
        return True, "Prerequisites met"
        
    except Exception as e:
        logger.error(f"Error checking prerequisites: {str(e)}")
        return False, f"Error validating prerequisites: {str(e)}"


def create_quiz_error(error_message):
    """Create display for quiz generation errors"""
    return html.Div([
        html.Div([
            html.I(className="fas fa-exclamation-circle", 
                   style={'fontSize': '4rem', 'color': '#ef4444', 'marginBottom': '1.5rem'}),
            html.H3("Quiz Generation Error", style={'color': '#1f2937', 'marginBottom': '1rem'}),
            html.P(error_message, style={'color': '#6b7280', 'fontSize': '1.2rem', 'marginBottom': '2rem'}),
            dcc.Link(
                dbc.Button("Return to Courses", color="primary", size="lg"),
                href="/courses",
                style={'textDecoration': 'none'}
            )
        ], className="text-center py-5")
    ], className="container-fluid bg-white rounded-lg shadow-lg p-4", 
       style={'maxWidth': '600px', 'margin': 'auto', 'marginTop': '2rem'})


def create_quiz_not_found(error_message):
    """Create display for when quiz or chapter is not found"""
    return html.Div([
        html.Div([
            html.I(className="fas fa-exclamation-circle", 
                   style={'fontSize': '4rem', 'color': '#ef4444', 'marginBottom': '1.5rem'}),
            html.H3("Quiz Not Found", style={'color': '#1f2937', 'marginBottom': '1rem'}),
            html.P(error_message, style={'color': '#6b7280', 'fontSize': '1.2rem', 'marginBottom': '2rem'}),
            dcc.Link(
                dbc.Button("Return to Courses", color="primary", size="lg"),
                href="/courses",
                style={'textDecoration': 'none'}
            )
        ], className="text-center py-5")
    ], className="container-fluid bg-white rounded-lg shadow-lg p-4", 
       style={'maxWidth': '600px', 'margin': 'auto', 'marginTop': '2rem'})


def create_locked_quiz_page(course_title, chapter, course_id, error_message):
    """Create display for locked quiz"""
    chapter_key = f"{course_id}_{chapter['id']}"
    return html.Div([
        html.Nav([
            html.Ol([
                html.Li(dcc.Link("Courses", href="/courses", className="text-decoration-none text-white-50"), 
                       className="breadcrumb-item"),
                html.Li(course_title, className="breadcrumb-item text-white-50"),
                html.Li(chapter['title'], className="breadcrumb-item text-white-50"),
                html.Li("Quiz", className="breadcrumb-item active text-white")
            ], className="breadcrumb bg-transparent mb-3")
        ]),
        html.Div([
            html.I(className="fas fa-lock", 
                   style={'fontSize': '4rem', 'color': '#f59e0b', 'marginBottom': '1.5rem'}),
            html.H3("Quiz Locked", style={'color': '#1f2937', 'marginBottom': '1rem'}),
            html.P(error_message, style={'color': '#6b7280', 'fontSize': '1.2rem', 'marginBottom': '2rem'}),
            dcc.Link(
                dbc.Button("Back to Chapter", color="primary", size="lg"),
                href=f"/chapter/{chapter_key}",
                style={'textDecoration': 'none'}
            )
        ], className="text-center py-5")
    ], className="container-fluid bg-white rounded-lg shadow-lg p-4", 
       style={'maxWidth': '600px', 'margin': 'auto', 'marginTop': '2rem'})


def create_prerequisite_error_page(course_title, chapter, course_id, error_message):
    """Create display for quiz prerequisite errors"""
    chapter_key = f"{course_id}_{chapter['id']}"
    return html.Div([
        html.Nav([
            html.Ol([
                html.Li(dcc.Link("Courses", href="/courses", className="text-decoration-none text-white-50"), 
                       className="breadcrumb-item"),
                html.Li(course_title, className="breadcrumb-item text-white-50"),
                html.Li(chapter['title'], className="breadcrumb-item text-white-50"),
                html.Li("Quiz", className="breadcrumb-item active text-white")
            ], className="breadcrumb bg-transparent mb-3")
        ]),
        html.Div([
            html.I(className="fas fa-exclamation-triangle", 
                   style={'fontSize': '4rem', 'color': '#f59e0b', 'marginBottom': '1.5rem'}),
            html.H3("Prerequisite Not Met", style={'color': '#1f2937', 'marginBottom': '1rem'}),
            html.P(error_message, style={'color': '#6b7280', 'fontSize': '1.2rem', 'marginBottom': '2rem'}),
            dcc.Link(
                dbc.Button("Return to Chapter", color="primary", size="lg"),
                href=f"/chapter/{chapter_key}",
                style={'textDecoration': 'none'}
            )
        ], className="text-center py-5")
    ], className="container-fluid bg-white rounded-lg shadow-lg p-4", 
       style={'maxWidth': '600px', 'margin': 'auto', 'marginTop': '2rem'})


def create_generation_loading_indicator(chapter_key):
    """Enhanced loading indicator with progress stages"""
    return html.Div([
        html.Div([
            html.Div([
                html.I(className="fas fa-robot mb-4", 
                      style={'fontSize': '4rem', 'color': '#8b5cf6'}),
                
                html.H3("AI Quiz Generation in Progress", className="text-primary mb-3"),
                
                # Progress stages
                html.Div([
                    html.Div([
                        html.I(className="fas fa-book-open me-2"),
                        "Analyzing chapter content..."
                    ], id={'type': 'progress-stage-1', 'chapter': chapter_key}, 
                       className="progress-stage mb-2"),
                    
                    html.Div([
                        html.I(className="fas fa-brain me-2"),
                        "Generating personalized questions..."
                    ], id={'type': 'progress-stage-2', 'chapter': chapter_key}, 
                       className="progress-stage mb-2"),
                    
                    html.Div([
                        html.I(className="fas fa-check-circle me-2"),
                        "Finalizing quiz structure..."
                    ], id={'type': 'progress-stage-3', 'chapter': chapter_key}, 
                       className="progress-stage mb-2")
                ], className="text-start mb-4"),
                
                # Spinner
                dbc.Spinner(color="primary", size="lg"),
                
                html.P("This process typically takes 30-60 seconds", 
                      className="text-muted mt-3"),
                
                html.P("Please stay on this page while we generate your personalized quiz", 
                      className="small text-muted")
                
            ], className="text-center p-5")
        ], className="bg-white rounded-lg shadow-lg")
    ], 
    id={'type': 'quiz-loading', 'chapter': chapter_key}, 
    className="quiz-loading-overlay",
    style={'display': 'none'})



def create_content_readiness_section(course_id, chapter_id, chapter_key):
    """Create content readiness validation section"""
    try:
        chapter_content, content_error, is_structured = get_chapter_content_with_validation(course_id, chapter_id)
        
        if content_error:
            return html.Div([
                dbc.Alert([
                    html.I(className="fas fa-exclamation-triangle me-2"),
                    html.Strong("Content Issue: "), content_error,
                    html.Hr(),
                    html.P("Quiz will use fallback questions if content is not ready.", className="mb-0 small")
                ], color="warning", className="mb-4")
            ])
        
        if not chapter_content:
            return html.Div([
                dbc.Alert([
                    html.I(className="fas fa-info-circle me-2"),
                    "Limited content available - quiz will use general questions."
                ], color="info", className="mb-4")
            ])
        
        # Show content readiness status
        word_count = len(chapter_content.split()) if chapter_content else 0
        
        return html.Div([
            html.Div([
                html.I(className="fas fa-check-circle me-2", style={'color': '#10b981'}),
                html.Strong("Content Ready: "),
                html.Span(f"{word_count:,} words available for personalized quiz generation", className="text-muted")
            ], className="p-3 bg-light rounded mb-4")
        ])
        
    except Exception as e:
        logger.error(f"Error checking content readiness: {str(e)}")
        return html.Div([
            dbc.Alert([
                html.I(className="fas fa-exclamation-triangle me-2"),
                "Unable to verify content readiness - using fallback quiz generation."
            ], color="warning", className="mb-4")
        ])


def create_quiz_start_section(chapter_key, chapter):
    """Enhanced quiz start section with modern UI - LOGIC UNCHANGED"""
    return html.Div([
        html.Div([
            # Header section (same content, enhanced styling)
            html.H2([
                html.I(className="fas fa-robot me-3", style={'color': '#8b5cf6'}),
                "AI-Powered Personalized Quiz"
            ], className="mb-3 text-center", style={'fontSize': '2.5rem', 'fontWeight': '700'}),
            
            html.P([
                "Our advanced AI system will analyze the chapter content and generate ",
                "personalized questions tailored to your learning progress and style."
            ], className="lead text-muted text-center mb-5", style={'fontSize': '1.2rem'}),
            
            # Enhanced feature showcase
            html.Div([
                html.Div([
                    html.Div([
                        html.Div(className="feature-icon", 
                                style={'--icon-color-1': '#8b5cf6', '--icon-color-2': '#a855f7'}, 
                                children=[html.I(className="fas fa-brain")]),
                        html.H5("Smart Generation", className="fw-bold mb-2"),
                        html.P("AI creates questions based on your learning profile and chapter content",
                              className="text-muted")
                    ], className="feature-card")
                ], className="col-lg-3 col-md-6 mb-4"),
                
                html.Div([
                    html.Div([
                        html.Div(className="feature-icon", 
                                style={'--icon-color-1': '#10b981', '--icon-color-2': '#059669'}, 
                                children=[html.I(className="fas fa-chart-line")]),
                        html.H5("Adaptive Difficulty", className="fw-bold mb-2"),
                        html.P("Questions adapt to your skill level and previous performance",
                              className="text-muted")
                    ], className="feature-card")
                ], className="col-lg-3 col-md-6 mb-4"),
                
                html.Div([
                    html.Div([
                        html.Div(className="feature-icon", 
                                style={'--icon-color-1': '#f59e0b', '--icon-color-2': '#d97706'}, 
                                children=[html.I(className="fas fa-comments")]),
                        html.H5("Detailed Feedback", className="fw-bold mb-2"),
                        html.P("Get comprehensive explanations and personalized learning recommendations",
                              className="text-muted")
                    ], className="feature-card")
                ], className="col-lg-3 col-md-6 mb-4"),
                
                html.Div([
                    html.Div([
                        html.Div(className="feature-icon", 
                                style={'--icon-color-1': '#6366f1', '--icon-color-2': '#4f46e5'}, 
                                children=[html.I(className="fas fa-trophy")]),
                        html.H5("Progress Tracking", className="fw-bold mb-2"),
                        html.P("Monitor your learning journey with detailed analytics",
                              className="text-muted")
                    ], className="feature-card")
                ], className="col-lg-3 col-md-6 mb-4")
            ], className="row mb-5"),
            
            # Enhanced quiz specifications
            html.Div([
                html.H4("Quiz Configuration", className="mb-4 text-primary text-center",
                       style={'fontSize': '1.8rem', 'fontWeight': '600'}),
                        
                html.Div([
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-list-ol me-3", style={'color': '#6366f1'}),
                            html.Div([
                                html.Strong("Questions"),
                                html.Div("5 multiple choice questions", className="text-muted small")
                            ])
                        ], className="d-flex align-items-center")
                    ], className="config-item"),
                                
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-clock me-3", style={'color': '#f59e0b'}),
                            html.Div([
                                html.Strong("Time Limit"),
                                html.Div("No time pressure (recommended: 15 min)", className="text-muted small")
                            ])
                        ], className="d-flex align-items-center")
                    ], className="config-item"),
                                
                    html.Div([
                        html.Div([
                            html.I(className="fas fa-trophy me-3", style={'color': '#10b981'}),
                            html.Div([
                                html.Strong("Passing Score"),
                                html.Div("70% required to unlock next chapter", className="text-muted small")
                            ])
                        ], className="d-flex align-items-center")
                    ], className="config-item mb-0")
                ], className="col-md-8"),
                            
                html.Div([
                    html.I(className="fas fa-tags me-2", style={'color': '#8b5cf6'}),
                    html.Strong("Topics Covered:")
                ], className="mb-3"),
                html.Div([
                    html.Span(topic, 
                             className="badge me-1 mb-1",
                             style={
                                 'background': 'linear-gradient(45deg, #667eea, #764ba2)',
                                 'color': 'white',
                                 'padding': '8px 16px',
                                 'borderRadius': '20px',
                                 'fontSize': '0.9rem'
                             })
                    for topic in chapter.get('topics', ['General Content'])[:5]
                ])
            ], className="quiz-config-card mb-5"),
                    
            # Enhanced generation button
            html.Div([
                dbc.Button([
                    html.I(className="fas fa-sparkles me-3"),
                    "Generate AI Quiz"
                ], 
                id={'type': 'generate-quiz-btn', 'chapter': chapter_key}, 
                className="enhanced-generate-btn")
            ], className="text-center")
        ], className="col-lg-10 mx-auto")
    ], className="p-5 enhanced-quiz-start")

def create_quiz_header(course_title, chapter, chapter_key):
    """Create enhanced quiz header with navigation"""
    return html.Div([
        html.Div([
            # Navigation breadcrumb
            html.Nav([
                html.Ol([
                    html.Li(dcc.Link("Courses", href="/courses", className="text-decoration-none text-white-50"), 
                           className="breadcrumb-item"),
                    html.Li(course_title, className="breadcrumb-item text-white-50"),
                    html.Li(chapter['title'], className="breadcrumb-item text-white-50"),
                    html.Li("Quiz", className="breadcrumb-item active text-white")
                ], className="breadcrumb bg-transparent mb-3")
            ]),
            
            # Main title
            html.H1([
                html.I(className="fas fa-brain me-3", style={'color': '#ffffff'}),
                f"AI Quiz: {chapter['title']}"
            ], className="display-5 mb-2 text-white"),
            
            html.H4(course_title, className="text-white-50 mb-0"),
            
            # Back button
            html.Div([
                dcc.Link([
                    html.I(className="fas fa-arrow-left me-2"),
                    "Back to Chapter"
                ], href=f"/chapter/{chapter_key}", className="btn btn-light btn-lg mt-3")
            ])
        ], className="container-fluid py-4")
    ], style={
        'background': 'linear-gradient(135deg, #667eea 0%, #764ba2 100%)',
        'marginBottom': '2rem'
    })


def create_enhanced_quiz_history_section(recent_quiz, chapter_key):
    """Enhanced quiz history with detailed metrics"""
    percentage = recent_quiz.get('percentage', 0)
    passed = percentage >= 70
    
    return html.Div([
        html.Div([
            html.H4([
                html.I(className="fas fa-history me-2", style={'color': '#6366f1'}),
                "Previous Attempt"
            ], className="mb-3"),
            
            html.Div([
                # Score display
                html.Div([
                    html.H2(f"{percentage:.0f}%", 
                           className="display-6 fw-bold mb-1",
                           style={'color': '#10b981' if passed else '#ef4444'}),
                    html.P(f"{recent_quiz.get('score', 0)}/{recent_quiz.get('total_questions', 0)} correct",
                          className="text-muted mb-2"),
                    html.Div([
                        html.I(className="fas fa-check-circle" if passed else "fas fa-times-circle",
                              style={'color': '#10b981' if passed else '#ef4444', 'marginRight': '0.5rem'}),
                        html.Span("Passed" if passed else "Need Improvement",
                                 style={'color': '#10b981' if passed else '#ef4444', 'fontWeight': '600'})
                    ])
                ], className="col-md-3 text-center"),
                
                # Details
                html.Div([
                    html.Div([
                        html.I(className="fas fa-calendar me-2", style={'color': '#6b7280'}),
                        html.Strong("Date: "),
                        recent_quiz.get('created_at', 'N/A')[:10]
                    ], className="mb-2"),
                    html.Div([
                        html.I(className="fas fa-clock me-2", style={'color': '#6b7280'}),
                        html.Strong("Time: "),
                        f"{recent_quiz.get('time_taken', 0)} seconds"
                    ], className="mb-2"),
                    html.Div([
                        html.I(className="fas fa-trophy me-2", style={'color': '#6b7280'}),
                        html.Strong("Status: "),
                        "Chapter Unlocked" if passed else "Retake Required"
                    ])
                ], className="col-md-6"),
                
                # Actions
                html.Div([
                    dbc.Button([
                        html.I(className="fas fa-eye me-2"),
                        "View Results"
                    ], color="outline-primary", className="me-2 mb-2",
                    id=f'view-results-{chapter_key}'),
                    
                    dbc.Button([
                        html.I(className="fas fa-redo me-2"),
                        "Try Again"
                    ], color="warning" if not passed else "outline-secondary", className="mb-2")
                ], className="col-md-3 text-end")
            ], className="row align-items-center")
        ], className="p-4")
    ], className="bg-white rounded-lg shadow-sm mb-4",
    style={'border': f'2px solid {"#10b981" if passed else "#ef4444"}20'})


def generate_basic_recommendations(percentage):
    """Generate basic recommendations based on score"""
    if percentage >= 90:
        return [
            "Excellent work! You've mastered this material",
            "Consider helping other students with similar topics",
            "Move on to advanced materials in this subject area"
        ]
    elif percentage >= 80:
        return [
            "Great job! Review any questions you missed",
            "Continue to build on this strong foundation",
            "Practice applying these concepts in new situations"
        ]
    elif percentage >= 70:
        return [
            "Good work! Review the areas where you had difficulty",
            "Make sure you understand the explanations for incorrect answers",
            "Continue practicing to strengthen your knowledge"
        ]
    elif percentage >= 60:
        return [
            "You're on the right track but need more review",
            "Focus on understanding key concepts rather than memorizing",
            "Consider re-reading the chapter material"
        ]
    else:
        return [
            "Review the chapter material thoroughly",
            "Take notes on key concepts and definitions", 
            "Ask for help if you're struggling with the material",
            "Consider retaking the quiz after additional study"
        ]


def generate_basic_next_steps(percentage):
    """Generate basic next steps based on performance"""
    if percentage >= 70:
        return [
            "Continue to the next chapter",
            "Review any weak areas periodically",
            "Apply what you've learned in practice exercises"
        ]
    else:
        return [
            "Review the chapter content thoroughly",
            "Focus on areas where you scored poorly",
            "Retake the quiz when you feel ready",
            "Consider seeking additional help or resources"
        ]