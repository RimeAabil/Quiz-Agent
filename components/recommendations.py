# components/recommendations.py - Enhanced with AI Integration
"""
AI Recommendations Component - Integrated with AI Workflow
Provides personalized course and content recommendations using the AI recommendation agent
"""

import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
from database.database import DatabaseManager
import json
from datetime import datetime, timedelta
import logging

# Import AI workflow components
from ai_workflow import AIWorkflowManager, generate_feedback
from typing import Dict, Any, List

logger = logging.getLogger(__name__)

def create_recommendations_page(user_data):
    """Create AI recommendations page with real AI-powered suggestions"""
    if not user_data:
        return html.Div("Please log in to view recommendations", className="container-fluid")
    
    db = DatabaseManager()
    user_id = user_data['user_id']
    
    try:
        # Fetch user progress and quiz history
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id, limit=50)
        
        # Generate AI-powered recommendations using the workflow
        recommendations = generate_ai_recommendations(user_data, progress, quiz_history)
        
        return html.Div([
            # Header with AI indicator
            create_ai_recommendations_header(user_data, recommendations.get('confidence_score', 85)),
            
            # AI-Generated Quick Actions
            create_ai_quick_actions_section(recommendations.get('next_steps', [])),
            
            # AI-Curated Resources
            create_ai_resources_section(recommendations.get('resources', [])),
            
            # AI Learning Path
            create_ai_learning_path_section(recommendations.get('learning_path', [])),
            
            # AI Study Tips
            create_ai_study_tips_section(recommendations.get('study_tips', [])),
            
            # Performance Insights with AI Analysis
            create_ai_performance_insights_section(recommendations.get('performance_insights', [])),
            
            # Video Recommendations 
            create_ai_video_recommendations_section(recommendations.get('video_recommendations', [])),
            
            # Course Suggestions
            create_ai_course_suggestions_section(recommendations.get('course_suggestions', [])),
            
            # Auto-refresh component
            dcc.Interval(id='recommendations-refresh', interval=300000, n_intervals=0)  # 5 minutes
            
        ], className="container-fluid")
        
    except Exception as e:
        logger.error(f"Error loading AI recommendations: {str(e)}")
        return create_fallback_recommendations_page(user_data)

def generate_ai_recommendations(user_data: Dict[str, Any], progress: Dict[str, Any], quiz_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate comprehensive AI recommendations using the workflow system"""
    try:
        # Initialize AI Workflow Manager
        ai_manager = AIWorkflowManager()
        
        if not ai_manager.connection_verified:
            logger.warning("AI connection not verified, using fallback recommendations")
            return generate_fallback_recommendations(user_data, progress, quiz_history)
        
        # Create evaluation data from quiz history for AI analysis
        evaluation_data = create_evaluation_summary(quiz_history, progress)
        
        # Generate comprehensive AI feedback which includes resources and learning paths
        ai_feedback = generate_feedback(user_data, evaluation_data)
        
        if 'error' in ai_feedback:
            logger.error(f"AI feedback generation failed: {ai_feedback['error']}")
            return generate_fallback_recommendations(user_data, progress, quiz_history)
        
        # Generate additional AI recommendations using the specialized agents
        additional_recommendations = generate_specialized_recommendations(user_data, quiz_history, progress, ai_manager)
        
        # Combine and structure all recommendations
        comprehensive_recommendations = {
            'next_steps': ai_feedback.get('next_steps', []),
            'resources': ai_feedback.get('resources', []),
            'learning_path': ai_feedback.get('learning_path', []),
            'study_tips': ai_feedback.get('study_tips', []),
            'performance_insights': ai_feedback.get('insights', []),
            'video_recommendations': additional_recommendations.get('videos', []),
            'course_suggestions': additional_recommendations.get('courses', []),
            'confidence_score': calculate_recommendation_confidence(quiz_history, progress),
            'generated_at': datetime.now().isoformat(),
            'ai_generated': True
        }
        
        logger.info(f"Generated AI recommendations with {len(comprehensive_recommendations.get('resources', []))} resources")
        return comprehensive_recommendations
        
    except Exception as e:
        logger.error(f"AI recommendation generation failed: {str(e)}")
        return generate_fallback_recommendations(user_data, progress, quiz_history)

def create_evaluation_summary(quiz_history: List[Dict[str, Any]], progress: Dict[str, Any]) -> Dict[str, Any]:
    """Create evaluation summary for AI analysis"""
    if not quiz_history:
        return {
            'percentage': 0,
            'total_questions': 0,
            'correct_answers': 0,
            'topics_breakdown': {},
            'recent_performance': []
        }
    
    # Calculate overall metrics
    total_questions = sum(q.get('total_questions', 0) for q in quiz_history)
    correct_answers = sum(q.get('correct_answers', 0) for q in quiz_history)
    avg_percentage = sum(q.get('percentage', 0) for q in quiz_history) / len(quiz_history)
    
    # Analyze by topics
    topics_breakdown = {}
    for quiz in quiz_history:
        course_id = quiz.get('course_id', 'Unknown')
        chapter_id = quiz.get('chapter_id', 'Unknown')
        topic = f"{course_id.replace('_', ' ').title()} - Chapter {chapter_id}"
        
        if topic not in topics_breakdown:
            topics_breakdown[topic] = {'correct': 0, 'total': 0, 'attempts': 0}
        
        topics_breakdown[topic]['correct'] += quiz.get('correct_answers', 0)
        topics_breakdown[topic]['total'] += quiz.get('total_questions', 0)
        topics_breakdown[topic]['attempts'] += 1
    
    # Calculate percentages for each topic
    for topic, data in topics_breakdown.items():
        if data['total'] > 0:
            data['percentage'] = (data['correct'] / data['total']) * 100
        else:
            data['percentage'] = 0
    
    # Recent performance trend
    recent_performance = [q.get('percentage', 0) for q in quiz_history[-5:]]
    
    return {
        'percentage': avg_percentage,
        'total_questions': total_questions,
        'correct_answers': correct_answers,
        'topics_breakdown': topics_breakdown,
        'recent_performance': recent_performance,
        'quiz_count': len(quiz_history)
    }

def generate_specialized_recommendations(user_data: Dict[str, Any], quiz_history: List[Dict[str, Any]], 
                                       progress: Dict[str, Any], ai_manager: AIWorkflowManager) -> Dict[str, Any]:
    """Generate specialized video and course recommendations using AI agents"""
    try:
        from crewai import Agent, Task, Crew
        
        llm = ai_manager._create_llm(temperature=0.5, max_tokens=2000)
        if not llm:
            return {'videos': [], 'courses': []}
        
        # Video Recommendation Agent
        video_curator = Agent(
            role="Educational Video Curator",
            goal="Recommend specific educational videos based on learning needs and performance",
            backstory="""You are a digital learning specialist who curates educational video content. 
            You recommend specific YouTube channels, online courses, and video tutorials that match learning styles and skill gaps.""",
            llm=llm,
            verbose=True
        )
        
        # Course Recommendation Agent  
        course_advisor = Agent(
            role="Course Recommendation Advisor",
            goal="Suggest relevant courses and learning programs based on user progress and goals",
            backstory="""You are an educational pathway advisor who recommends courses, certifications, and learning programs. 
            You understand learning progressions and can suggest appropriate next steps.""",
            llm=llm,
            verbose=True
        )
        
        # Performance analysis for context
        performance_context = analyze_user_performance(quiz_history, progress)
        
        # Video recommendation task
        video_task = Task(
            description=f"""
            Recommend 5-8 educational videos based on user performance:
            
            User Profile: {json.dumps(user_data)}
            Performance Analysis: {performance_context}
            
            For each video recommendation, provide:
            - Title
            - Description (brief)
            - Estimated duration
            - Skill level (beginner/intermediate/advanced)
            - Why this video is relevant
            - Channel/Platform (YouTube, Coursera, etc.)
            
            Focus on areas where the user needs improvement while also reinforcing strengths.
            Output as JSON list of video objects.
            """,
            agent=video_curator,
            expected_output="JSON list of video recommendations"
        )
        
        # Course recommendation task
        course_task = Task(
            description=f"""
            Recommend 4-6 courses or learning programs:
            
            User Profile: {json.dumps(user_data)}
            Performance Analysis: {performance_context}
            
            For each course, provide:
            - Title
            - Description
            - Difficulty level
            - Estimated duration  
            - Platform/Provider
            - Prerequisites (if any)
            - Key learning outcomes
            - Why this course matches user needs
            
            Include a mix of foundational reinforcement and advancement opportunities.
            Output as JSON list of course objects.
            """,
            agent=course_advisor,
            expected_output="JSON list of course recommendations"
        )
        
        # Create and run crew
        recommendation_crew = Crew(
            agents=[video_curator, course_advisor],
            tasks=[video_task, course_task],
            verbose=True
        )
        
        result = recommendation_crew.kickoff()
        
        # Parse results
        if hasattr(result, "final_output"):
            output_str = result.final_output
        else:
            output_str = str(result)
        
        try:
            # Clean and parse the JSON output
            cleaned_output = clean_json_string(output_str)
            recommendations = json.loads(cleaned_output)
            
            return {
                'videos': recommendations.get('videos', []),
                'courses': recommendations.get('courses', [])
            }
            
        except Exception as parse_error:
            logger.error(f"Failed to parse specialized recommendations: {parse_error}")
            return {'videos': [], 'courses': []}
        
    except Exception as e:
        logger.error(f"Specialized recommendations failed: {str(e)}")
        return {'videos': [], 'courses': []}

def analyze_user_performance(quiz_history: List[Dict[str, Any]], progress: Dict[str, Any]) -> str:
    """Create performance analysis text for AI agents"""
    if not quiz_history:
        return "New user with no quiz history. Focus on beginner-friendly content."
    
    recent_scores = [q.get('percentage', 0) for q in quiz_history[-3:]]
    avg_recent = sum(recent_scores) / len(recent_scores) if recent_scores else 0
    overall_avg = sum(q.get('percentage', 0) for q in quiz_history) / len(quiz_history)
    
    # Identify patterns
    analysis = f"Overall Average: {overall_avg:.1f}%, Recent Average: {avg_recent:.1f}%\n"
    
    if avg_recent > overall_avg + 10:
        analysis += "Trend: Improving significantly\n"
    elif avg_recent < overall_avg - 10:
        analysis += "Trend: Recent decline, needs support\n"
    else:
        analysis += "Trend: Stable performance\n"
    
    # Topic analysis
    topic_performance = {}
    for quiz in quiz_history:
        course = quiz.get('course_id', 'unknown')
        percentage = quiz.get('percentage', 0)
        
        if course not in topic_performance:
            topic_performance[course] = []
        topic_performance[course].append(percentage)
    
    strong_topics = []
    weak_topics = []
    
    for topic, scores in topic_performance.items():
        avg_score = sum(scores) / len(scores)
        if avg_score >= 80:
            strong_topics.append(topic)
        elif avg_score < 60:
            weak_topics.append(topic)
    
    if strong_topics:
        analysis += f"Strong Areas: {', '.join(strong_topics)}\n"
    if weak_topics:
        analysis += f"Weak Areas: {', '.join(weak_topics)}\n"
    
    return analysis

def calculate_recommendation_confidence(quiz_history: List[Dict[str, Any]], progress: Dict[str, Any]) -> int:
    """Calculate confidence score for recommendations"""
    base_score = 50
    
    # More quiz history = higher confidence
    quiz_count = len(quiz_history)
    if quiz_count >= 10:
        base_score += 25
    elif quiz_count >= 5:
        base_score += 15
    elif quiz_count >= 1:
        base_score += 10
    
    # Progress tracking adds confidence
    total_chapters = sum(len(course_chapters) for course_chapters in progress.values())
    if total_chapters >= 5:
        base_score += 15
    elif total_chapters >= 2:
        base_score += 10
    
    # Consistent performance adds confidence
    if quiz_history:
        scores = [q.get('percentage', 0) for q in quiz_history]
        if len(scores) > 2:
            variance = sum((score - sum(scores)/len(scores))**2 for score in scores) / len(scores)
            if variance < 100:  # Low variance = consistent performance
                base_score += 10
    
    return min(base_score, 95)  # Cap at 95%

def clean_json_string(json_string: str) -> str:
    """Clean AI output to extract valid JSON"""
    import re
    
    # Remove markdown code fences
    json_string = re.sub(r'```(?:json)?\n?([\s\S]*?)\n?```', r'\1', json_string)
    
    # Extract JSON objects/arrays
    json_patterns = [
        r'\{[\s\S]*\}',  # Object
        r'\[[\s\S]*\]'   # Array
    ]
    
    for pattern in json_patterns:
        matches = list(re.finditer(pattern, json_string, re.DOTALL))
        if matches:
            largest_match = max(matches, key=lambda m: len(m.group(0)))
            json_string = largest_match.group(0)
            break
    
    # Clean up common issues
    json_string = re.sub(r'[\x00-\x1F\x7F-\x9F]', '', json_string)  # Remove control chars
    json_string = re.sub(r',\s*([\]}])', r'\1', json_string)  # Remove trailing commas
    json_string = json_string.strip()
    
    return json_string

def create_ai_recommendations_header(user_data: Dict[str, Any], confidence_score: int) -> html.Div:
    """Create header showing AI-powered recommendations with confidence indicator"""
    confidence_color = "#10b981" if confidence_score >= 80 else "#f59e0b" if confidence_score >= 60 else "#ef4444"
    
    return html.Div([
        html.Div([
            html.Div([
                html.H1([
                    html.I(className="fas fa-brain", style={'marginRight': '1rem', 'color': '#8b5cf6'}),
                    "AI-Powered Learning Recommendations"
                ], style={'color': 'var(--primary-purple)', 'marginBottom': '0.5rem', 'fontWeight': '700'}),
                html.P([
                    "Personalized suggestions generated by our AI learning assistant based on your progress and performance"
                ], style={'color': '#6b7280', 'fontSize': '1.1rem', 'marginBottom': '0'})
            ], className="col-md-8"),
            
            html.Div([
                html.Div([
                    html.Div([
                        html.I(className="fas fa-robot", style={
                            'fontSize': '2rem', 
                            'color': '#8b5cf6',
                            'marginBottom': '0.5rem'
                        }),
                        html.Div([
                            html.Strong(f"{confidence_score}% Confidence", style={
                                'color': confidence_color,
                                'fontSize': '1rem',
                                'fontWeight': '700'
                            }),
                            html.Br(),
                            html.Span("AI Analysis", style={'color': '#6b7280', 'fontSize': '0.8rem'})
                        ])
                    ], style={'textAlign': 'center'})
                ], style={
                    'background': f'linear-gradient(135deg, {confidence_color}15, {confidence_color}05)',
                    'border': f'2px solid {confidence_color}30',
                    'borderRadius': '12px',
                    'padding': '1rem'
                })
            ], className="col-md-4")
        ], className="row align-items-center")
    ], className="dashboard-card mb-4")

def create_ai_quick_actions_section(next_steps: List[Dict[str, Any]]) -> html.Div:
    """Create AI-generated quick actions section"""
    if not next_steps:
        next_steps = [
            {
                'title': 'Continue Learning',
                'description': 'Take the next quiz to improve your understanding',
                'priority': 'high',
                'action': '/courses',
                'estimated_time': '15 minutes'
            }
        ]
    
    action_cards = []
    
    for step in next_steps[:4]:  # Limit to 4 actions
        priority = step.get('priority', 'medium')
        priority_colors = {
            'high': '#ef4444',
            'medium': '#f59e0b', 
            'low': '#6b7280'
        }
        color = priority_colors.get(priority, '#6b7280')
        
        card = html.Div([
            html.Div([
                html.Div([
                    html.I(className="fas fa-bolt", style={
                        'fontSize': '1.5rem',
                        'color': color,
                        'marginBottom': '0.75rem'
                    }),
                    html.Div([
                        html.Span("AI Recommended", className="badge", style={
                            'background': '#8b5cf615',
                            'color': '#8b5cf6',
                            'fontSize': '0.7rem',
                            'marginBottom': '0.5rem'
                        })
                    ]),
                    html.H6(step.get('title', 'Action'), style={
                        'color': 'var(--primary-purple)',
                        'marginBottom': '0.5rem',
                        'fontWeight': '600'
                    }),
                    html.P(step.get('description', 'Recommended action'), style={
                        'color': '#6b7280',
                        'fontSize': '0.85rem',
                        'marginBottom': '0.75rem'
                    }),
                    html.Div([
                        html.Span([
                            html.I(className="fas fa-clock", style={'marginRight': '0.25rem'}),
                            step.get('estimated_time', '10 minutes')
                        ], className="badge bg-light text-dark me-2", style={'fontSize': '0.7rem'}),
                        html.Span(priority.title(), className="badge", style={
                            'background': color + '20',
                            'color': color,
                            'fontSize': '0.7rem'
                        })
                    ])
                ], style={'textAlign': 'center', 'padding': '1rem'})
            ], style={
                'border': f'2px solid {color}20',
                'borderRadius': '8px',
                'background': f'{color}05',
                'transition': 'all 0.3s ease',
                'cursor': 'pointer',
                'height': '100%'
            })
        ], className="col-md-6 col-lg-3 mb-3")
        
        action_cards.append(card)
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-magic", style={'marginRight': '0.75rem', 'color': '#8b5cf6'}),
            "AI Quick Actions"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div(action_cards, className="row")
    ], className="mb-5")

def create_ai_resources_section(resources: List[Dict[str, Any]]) -> html.Div:
    """Create AI-curated resources section"""
    if not resources:
        resources = [
            {
                'title': 'Python Documentation',
                'description': 'Official Python documentation for reference',
                'type': 'documentation',
                'estimated_time': '30 minutes',
                'reason': 'Strengthen foundational knowledge'
            }
        ]
    
    # Group resources by type
    resource_types = {}
    for resource in resources:
        resource_type = resource.get('type', 'other')
        if resource_type not in resource_types:
            resource_types[resource_type] = []
        resource_types[resource_type].append(resource)
    
    type_icons = {
        'documentation': 'fas fa-book',
        'video': 'fas fa-video',
        'tutorial': 'fas fa-play-circle', 
        'article': 'fas fa-newspaper',
        'book': 'fas fa-book-open',
        'practice': 'fas fa-dumbbell',
        'quiz': 'fas fa-question-circle',
        'other': 'fas fa-link'
    }
    
    type_colors = {
        'documentation': '#3b82f6',
        'video': '#ef4444',
        'tutorial': '#10b981',
        'article': '#f59e0b',
        'book': '#8b5cf6',
        'practice': '#06b6d4',
        'quiz': '#ec4899',
        'other': '#6b7280'
    }
    
    resource_sections = []
    
    for resource_type, type_resources in resource_types.items():
        icon = type_icons.get(resource_type, 'fas fa-link')
        color = type_colors.get(resource_type, '#6b7280')
        
        resource_cards = []
        for resource in type_resources[:3]:  # Limit per type
            card = html.Div([
                html.Div([
                    html.I(className=icon, style={
                        'fontSize': '1.5rem',
                        'color': color,
                        'marginBottom': '1rem'
                    }),
                    html.H6(resource.get('title', 'Resource'), style={
                        'color': 'var(--primary-purple)',
                        'marginBottom': '0.5rem'
                    }),
                    html.P(resource.get('description', 'No description available'), style={
                        'color': '#6b7280',
                        'fontSize': '0.9rem',
                        'marginBottom': '1rem'
                    }),
                    html.Div([
                        html.Strong("AI Insight: ", style={'color': '#8b5cf6', 'fontSize': '0.8rem'}),
                        html.Span(resource.get('reason', 'Recommended for you'), style={
                            'color': '#374151',
                            'fontSize': '0.8rem'
                        })
                    ], style={'marginBottom': '1rem'}),
                    html.Div([
                        html.Span([
                            html.I(className="fas fa-clock", style={'marginRight': '0.25rem'}),
                            resource.get('estimated_time', '15 minutes')
                        ], className="badge bg-light text-dark", style={'fontSize': '0.7rem'})
                    ])
                ], style={'padding': '1.5rem', 'textAlign': 'center'})
            ], style={
                'border': f'2px solid {color}20',
                'borderRadius': '8px',
                'background': f'{color}05',
                'height': '100%'
            })
            
            resource_cards.append(html.Div([card], className="col-lg-4 mb-3"))
        
        if resource_cards:
            section = html.Div([
                html.H5([
                    html.I(className=icon, style={'marginRight': '0.5rem', 'color': color}),
                    resource_type.title() + " Resources"
                ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
                html.Div(resource_cards, className="row")
            ], className="mb-4")
            
            resource_sections.append(section)
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-graduation-cap", style={'marginRight': '0.75rem', 'color': '#10b981'}),
            "AI-Curated Learning Resources"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div(resource_sections)
    ], className="mb-5")

def create_ai_video_recommendations_section(videos: List[Dict[str, Any]]) -> html.Div:
    """Create AI video recommendations section"""
    if not videos:
        return html.Div()  # Hide section if no videos
    
    video_cards = []
    
    for video in videos[:6]:  # Limit to 6 videos
        skill_level = video.get('skill_level', 'intermediate')
        level_colors = {
            'beginner': '#10b981',
            'intermediate': '#f59e0b', 
            'advanced': '#ef4444'
        }
        level_color = level_colors.get(skill_level, '#6b7280')
        
        card = html.Div([
            html.Div([
                html.Div([
                    html.I(className="fas fa-play-circle", style={
                        'fontSize': '3rem',
                        'color': '#ef4444',
                        'marginBottom': '1rem'
                    }),
                    html.Div([
                        html.Span("AI Curated", className="badge", style={
                            'background': '#8b5cf615',
                            'color': '#8b5cf6',
                            'fontSize': '0.7rem',
                            'marginBottom': '0.5rem'
                        })
                    ]),
                    html.H6(video.get('title', 'Video Title'), style={
                        'color': 'var(--primary-purple)',
                        'marginBottom': '0.75rem',
                        'fontWeight': '600'
                    }),
                    html.P(video.get('description', 'No description'), style={
                        'color': '#6b7280',
                        'fontSize': '0.85rem',
                        'marginBottom': '1rem'
                    }),
                    html.Div([
                        html.Div([
                            html.Strong("Why recommended: ", style={'color': '#374151', 'fontSize': '0.8rem'}),
                            html.Span(video.get('relevance_reason', 'Matches your learning needs'), style={
                                'color': '#6b7280',
                                'fontSize': '0.8rem'
                            })
                        ], style={'marginBottom': '1rem'}),
                        html.Div([
                            html.Span([
                                html.I(className="fas fa-clock", style={'marginRight': '0.25rem'}),
                                video.get('estimated_duration', '10 minutes')
                            ], className="badge bg-light text-dark me-2", style={'fontSize': '0.7rem'}),
                            html.Span(skill_level.title(), className="badge", style={
                                'background': level_color + '20',
                                'color': level_color,
                                'fontSize': '0.7rem'
                            }),
                            html.Br(),
                            html.Small([
                                html.I(className="fab fa-youtube", style={'marginRight': '0.25rem', 'color': '#ef4444'}),
                                video.get('channel', 'Educational Channel')
                            ], style={'color': '#9ca3af', 'marginTop': '0.5rem'})
                        ])
                    ])
                ], style={'textAlign': 'center', 'padding': '1.5rem'})
            ], style={
                'border': '2px solid #ef444420',
                'borderRadius': '8px', 
                'background': '#ef444405',
                'height': '100%'
            })
        ], className="col-lg-6 col-xl-4 mb-4")
        
        video_cards.append(card)
    
    return html.Div([
        html.H3([
            html.I(className="fab fa-youtube", style={'marginRight': '0.75rem', 'color': '#ef4444'}),
            "AI-Recommended Videos"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div(video_cards, className="row")
    ], className="mb-5")

def create_ai_course_suggestions_section(courses: List[Dict[str, Any]]) -> html.Div:
    """Create AI course suggestions section"""
    if not courses:
        return html.Div()  # Hide if no courses
    
    course_cards = []
    
    for course in courses[:4]:  # Limit to 4 courses
        difficulty = course.get('difficulty_level', 'intermediate')
        difficulty_colors = {
            'beginner': '#10b981',
            'intermediate': '#f59e0b',
            'advanced': '#ef4444'
        }
        difficulty_color = difficulty_colors.get(difficulty, '#6b7280')
        
        prerequisites = course.get('prerequisites', [])
        learning_outcomes = course.get('learning_outcomes', [])
        
        card = html.Div([
            html.Div([
                html.Div([
                    html.I(className="fas fa-university", style={
                        'fontSize': '2.5rem',
                        'color': '#3b82f6',
                        'marginBottom': '1rem'
                    }),
                    html.Div([
                        html.Span("AI Suggested", className="badge", style={
                            'background': '#8b5cf615',
                            'color': '#8b5cf6',
                            'fontSize': '0.7rem',
                            'marginBottom': '0.5rem'
                        })
                    ]),
                    html.H5(course.get('title', 'Course Title'), style={
                        'color': 'var(--primary-purple)',
                        'marginBottom': '0.75rem',
                        'fontWeight': '600'
                    }),
                    html.P(course.get('description', 'Course description'), style={
                        'color': '#6b7280',
                        'fontSize': '0.9rem',
                        'marginBottom': '1rem'
                    }),
                    
                    # Prerequisites section
                    html.Div([
                        html.Strong("Prerequisites: ", style={'color': '#374151', 'fontSize': '0.8rem'}),
                        html.Span(', '.join(prerequisites) if prerequisites else 'None', style={
                            'color': '#6b7280',
                            'fontSize': '0.8rem'
                        })
                    ], style={'marginBottom': '0.75rem'}) if prerequisites or course.get('prerequisites') == [] else html.Div(),
                    
                    # Learning outcomes
                    html.Div([
                        html.Strong("You'll learn:", style={'color': '#374151', 'fontSize': '0.8rem', 'marginBottom': '0.5rem'}),
                        html.Ul([
                            html.Li(outcome, style={'color': '#6b7280', 'fontSize': '0.8rem'})
                            for outcome in learning_outcomes[:3]  # Show top 3
                        ], style={'paddingLeft': '1rem', 'marginBottom': '1rem'})
                    ]) if learning_outcomes else html.Div(),
                    
                    # Why recommended
                    html.Div([
                        html.Strong("Why recommended: ", style={'color': '#8b5cf6', 'fontSize': '0.8rem'}),
                        html.Span(course.get('match_reason', 'Matches your learning path'), style={
                            'color': '#374151',
                            'fontSize': '0.8rem'
                        })
                    ], style={'marginBottom': '1rem'}),
                    
                    # Course details badges
                    html.Div([
                        html.Span([
                            html.I(className="fas fa-clock", style={'marginRight': '0.25rem'}),
                            course.get('estimated_duration', '4 weeks')
                        ], className="badge bg-light text-dark me-2", style={'fontSize': '0.7rem'}),
                        html.Span(difficulty.title(), className="badge me-2", style={
                            'background': difficulty_color + '20',
                            'color': difficulty_color,
                            'fontSize': '0.7rem'
                        }),
                        html.Br(),
                        html.Small([
                            html.I(className="fas fa-building", style={'marginRight': '0.25rem'}),
                            course.get('platform', 'Online Platform')
                        ], style={'color': '#9ca3af', 'marginTop': '0.5rem'})
                    ])
                ], style={'textAlign': 'center', 'padding': '1.5rem'})
            ], style={
                'border': '2px solid #3b82f620',
                'borderRadius': '8px',
                'background': '#3b82f605',
                'height': '100%'
            })
        ], className="col-lg-6 mb-4")
        
        course_cards.append(card)
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-university", style={'marginRight': '0.75rem', 'color': '#3b82f6'}),
            "AI-Recommended Courses"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div(course_cards, className="row")
    ], className="mb-5")

def create_ai_learning_path_section(learning_path: List[Dict[str, Any]]) -> html.Div:
    """Create AI-generated learning path section"""
    if not learning_path:
        learning_path = [
            {
                'title': 'Review Fundamentals',
                'description': 'Strengthen your understanding of basic concepts',
                'priority': 'high',
                'estimated_time': '1 week',
                'benefit': 'Build solid foundation'
            }
        ]
    
    path_items = []
    
    for i, step in enumerate(learning_path[:5]):  # Limit to 5 steps
        priority = step.get('priority', 'medium')
        priority_colors = {
            'high': '#ef4444',
            'medium': '#f59e0b',
            'low': '#6b7280'
        }
        color = priority_colors.get(priority, '#6b7280')
        
        # Create step connector line (except for last item)
        connector = html.Div([
            html.Div(style={
                'width': '2px',
                'height': '3rem',
                'background': '#e5e7eb',
                'margin': '0 auto'
            })
        ]) if i < len(learning_path[:5]) - 1 else html.Div()
        
        step_item = html.Div([
            html.Div([
                html.Div([
                    html.Div([
                        html.Span(str(i + 1), style={
                            'color': 'white',
                            'fontWeight': '700',
                            'fontSize': '1rem'
                        })
                    ], style={
                        'width': '3rem',
                        'height': '3rem',
                        'borderRadius': '50%',
                        'background': f'linear-gradient(135deg, {color}, {color}80)',
                        'display': 'flex',
                        'alignItems': 'center',
                        'justifyContent': 'center',
                        'margin': '0 auto 1rem'
                    }),
                    html.H6(step.get('title', f'Step {i+1}'), style={
                        'color': 'var(--primary-purple)',
                        'marginBottom': '0.5rem',
                        'fontWeight': '600'
                    }),
                    html.P(step.get('description', 'Learning step description'), style={
                        'color': '#6b7280',
                        'fontSize': '0.9rem',
                        'marginBottom': '1rem'
                    }),
                    html.Div([
                        html.Div([
                            html.Strong("Expected Benefit: ", style={'color': '#10b981', 'fontSize': '0.8rem'}),
                            html.Span(step.get('benefit', 'Improve understanding'), style={
                                'color': '#374151',
                                'fontSize': '0.8rem'
                            })
                        ], style={'marginBottom': '0.75rem'}),
                        html.Div([
                            html.Span([
                                html.I(className="fas fa-clock", style={'marginRight': '0.25rem'}),
                                step.get('estimated_time', '1 week')
                            ], className="badge bg-light text-dark me-2", style={'fontSize': '0.7rem'}),
                            html.Span(priority.title() + ' Priority', className="badge", style={
                                'background': color + '20',
                                'color': color,
                                'fontSize': '0.7rem'
                            })
                        ])
                    ])
                ], style={'textAlign': 'center', 'padding': '1.5rem'})
            ], style={
                'border': f'2px solid {color}20',
                'borderRadius': '12px',
                'background': f'{color}05'
            }),
            connector
        ], className="mb-3")
        
        path_items.append(step_item)
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-route", style={'marginRight': '0.75rem', 'color': '#06b6d4'}),
            "AI Learning Path"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div([
            html.Div([
                html.Div(path_items, className="learning-path-container")
            ], className="col-lg-8 mx-auto")
        ], className="row")
    ], className="mb-5")

def create_ai_study_tips_section(study_tips: List[Dict[str, Any]]) -> html.Div:
    """Create AI study tips section"""
    if not study_tips:
        study_tips = [
            {
                'title': 'Regular Practice',
                'description': 'Set aside time daily for consistent learning',
                'category': 'productivity'
            },
            {
                'title': 'Active Learning',
                'description': 'Engage with material through quizzes and exercises',
                'category': 'retention'
            }
        ]
    
    # Convert string tips to dict format if needed
    formatted_tips = []
    for tip in study_tips:
        if isinstance(tip, str):
            formatted_tips.append({
                'title': tip[:50] + '...' if len(tip) > 50 else tip,
                'description': tip,
                'category': 'general'
            })
        elif isinstance(tip, dict):
            formatted_tips.append(tip)
    
    category_colors = {
        'productivity': '#3b82f6',
        'retention': '#10b981', 
        'visual': '#8b5cf6',
        'auditory': '#f59e0b',
        'improvement': '#ef4444',
        'advancement': '#06b6d4',
        'general': '#6b7280'
    }
    
    category_icons = {
        'productivity': 'fas fa-rocket',
        'retention': 'fas fa-brain',
        'visual': 'fas fa-eye',
        'auditory': 'fas fa-headphones',
        'improvement': 'fas fa-chart-line',
        'advancement': 'fas fa-trophy',
        'general': 'fas fa-lightbulb'
    }
    
    tip_cards = []
    
    for tip in formatted_tips[:6]:  # Limit to 6 tips
        category = tip.get('category', 'general')
        color = category_colors.get(category, '#6b7280')
        icon = category_icons.get(category, 'fas fa-lightbulb')
        
        card = html.Div([
            html.Div([
                html.I(className=icon, style={
                    'fontSize': '1.25rem',
                    'color': color,
                    'marginRight': '0.75rem'
                }),
                html.Div([
                    html.Div([
                        html.Span("AI Tip", className="badge me-2", style={
                            'background': '#8b5cf615',
                            'color': '#8b5cf6',
                            'fontSize': '0.7rem'
                        }),
                        html.Span(category.title(), className="badge", style={
                            'background': color + '20',
                            'color': color,
                            'fontSize': '0.7rem'
                        })
                    ], style={'marginBottom': '0.5rem'}),
                    html.H6(tip.get('title', 'Study Tip'), style={
                        'color': 'var(--primary-purple)',
                        'marginBottom': '0.5rem',
                        'fontWeight': '600'
                    }),
                    html.P(tip.get('description', 'AI-generated study advice'), style={
                        'color': '#6b7280',
                        'fontSize': '0.9rem',
                        'margin': '0'
                    })
                ], style={'flex': '1'})
            ], style={'display': 'flex', 'alignItems': 'flex-start'})
        ], style={
            'background': f'{color}08',
            'border': f'1px solid {color}30',
            'borderRadius': '8px',
            'padding': '1rem',
            'marginBottom': '0.75rem',
            'transition': 'all 0.3s ease'
        })
        
        tip_cards.append(card)
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-lightbulb", style={'marginRight': '0.75rem', 'color': '#f59e0b'}),
            "AI Study Tips"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div([
            html.Div(tip_cards)
        ])
    ], className="mb-5")

def create_ai_performance_insights_section(insights: List[Dict[str, Any]]) -> html.Div:
    """Create AI performance insights section"""
    if not insights:
        insights = [
            {
                'title': 'Learning Progress',
                'description': 'You are making steady progress in your learning journey',
                'type': 'info',
                'icon': 'fas fa-chart-line'
            }
        ]
    
    # Handle both string and dict insights
    formatted_insights = []
    for insight in insights:
        if isinstance(insight, str):
            formatted_insights.append({
                'title': 'AI Insight',
                'description': insight,
                'type': 'info',
                'icon': 'fas fa-brain'
            })
        elif isinstance(insight, dict):
            formatted_insights.append({
                'title': insight.get('title', 'AI Insight'),
                'description': insight.get('description', insight.get('insight', 'Learning analysis')),
                'type': insight.get('type', 'info'),
                'icon': insight.get('icon', 'fas fa-brain')
            })
    
    type_colors = {
        'success': '#10b981',
        'warning': '#f59e0b',
        'info': '#3b82f6',
        'error': '#ef4444'
    }
    
    insight_cards = []
    
    for insight in formatted_insights[:4]:  # Limit to 4 insights
        insight_type = insight.get('type', 'info')
        color = type_colors.get(insight_type, '#3b82f6')
        icon = insight.get('icon', 'fas fa-brain')
        
        card = html.Div([
            html.Div([
                html.I(className=icon, style={
                    'fontSize': '2rem',
                    'color': color,
                    'marginBottom': '1rem'
                }),
                html.Div([
                    html.Span("AI Analysis", className="badge", style={
                        'background': '#8b5cf615',
                        'color': '#8b5cf6',
                        'fontSize': '0.7rem',
                        'marginBottom': '0.5rem'
                    })
                ]),
                html.H6(insight.get('title', 'Insight'), style={
                    'color': color,
                    'marginBottom': '0.75rem',
                    'fontWeight': '600'
                }),
                html.P(insight.get('description', 'AI-generated insight'), style={
                    'color': '#374151',
                    'fontSize': '0.9rem',
                    'margin': '0'
                })
            ], style={'textAlign': 'center', 'padding': '1.5rem'})
        ], style={
            'background': f'{color}10',
            'border': f'2px solid {color}30',
            'borderRadius': '12px',
            'transition': 'all 0.3s ease',
            'height': '100%'
        })
        
        insight_cards.append(html.Div([card], className="col-md-6 col-lg-3 mb-4"))
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-brain", style={'marginRight': '0.75rem', 'color': '#8b5cf6'}),
            "AI Performance Insights"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        html.Div(insight_cards, className="row")
    ], className="mb-5")

def generate_fallback_recommendations(user_data: Dict[str, Any], progress: Dict[str, Any], quiz_history: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Generate fallback recommendations when AI is unavailable"""
    learning_style = user_data.get('learning_style', 'visual').lower()
    
    fallback_resources = [
        {
            'title': 'Python Official Documentation',
            'description': 'Comprehensive reference for Python programming',
            'type': 'documentation',
            'estimated_time': '30 minutes',
            'reason': 'Build foundational knowledge'
        },
        {
            'title': 'Interactive Python Tutorial',
            'description': 'Hands-on coding exercises and examples',
            'type': 'tutorial',
            'estimated_time': '45 minutes',
            'reason': 'Practice programming skills'
        }
    ]
    
    fallback_next_steps = [
        {
            'title': 'Continue Learning',
            'description': 'Take the next available quiz',
            'priority': 'high',
            'estimated_time': '15 minutes'
        }
    ]
    
    fallback_study_tips = [
        {
            'title': 'Regular Practice',
            'description': 'Set aside 30 minutes daily for coding practice',
            'category': 'productivity'
        },
        {
            'title': 'Use Visual Aids' if learning_style == 'visual' else 'Practice Out Loud',
            'description': 'Create diagrams and flowcharts' if learning_style == 'visual' else 'Explain concepts aloud to reinforce learning',
            'category': learning_style
        }
    ]
    
    return {
        'next_steps': fallback_next_steps,
        'resources': fallback_resources,
        'learning_path': [],
        'study_tips': fallback_study_tips,
        'performance_insights': ['Continue practicing to improve your skills'],
        'video_recommendations': [],
        'course_suggestions': [],
        'confidence_score': 60,
        'ai_generated': False
    }

def create_fallback_recommendations_page(user_data: Dict[str, Any]) -> html.Div:
    """Create fallback page when AI recommendations fail"""
    return html.Div([
        html.Div([
            html.H1([
                html.I(className="fas fa-exclamation-triangle", style={'marginRight': '1rem', 'color': '#f59e0b'}),
                "Learning Recommendations"
            ], style={'color': 'var(--primary-purple)', 'marginBottom': '0.5rem'}),
            html.P("AI recommendations are temporarily unavailable. Here are some general learning suggestions.", 
                  style={'color': '#6b7280', 'fontSize': '1.1rem'})
        ], className="dashboard-card mb-4"),
        
        html.Div([
            html.H4("Suggested Actions:", style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
            html.Ul([
                html.Li("Continue with your current course progression"),
                html.Li("Take practice quizzes to reinforce learning"),
                html.Li("Review previous chapter materials"),
                html.Li("Explore additional learning resources")
            ], style={'color': '#374151'})
        ], className="dashboard-card mb-4"),
        
        html.Div([
            html.P("AI-powered recommendations will be available again shortly. Please refresh the page to try again.", 
                  style={'color': '#6b7280', 'textAlign': 'center'})
        ], className="dashboard-card")
    ], className="container-fluid")

# Callback for refreshing recommendations
@callback(
    Output('recommendations-content', 'children'),
    Input('recommendations-refresh', 'n_intervals'),
    State('user-session', 'data'),
    prevent_initial_call=True
)
def refresh_recommendations(n_intervals, user_data):
    """Refresh AI recommendations periodically"""
    if not user_data or n_intervals == 0:
        return dash.no_update
    
    # Only refresh every few intervals to avoid excessive API calls
    if n_intervals % 3 != 0:
        return dash.no_update
    
    try:
        db = DatabaseManager()
        user_id = user_data['user_id']
        
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id, limit=50)
        
        recommendations = generate_ai_recommendations(user_data, progress, quiz_history)
        
        # Return updated sections without full page reload
        return create_recommendations_page(user_data)
        
    except Exception as e:
        logger.error(f"Failed to refresh recommendations: {str(e)}")
        return dash.no_update