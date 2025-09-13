"""
feedback.py - COMPREHENSIVE FIX for Feedback Component
Addresses data flow issues, answer indexing, and display problems
"""

import dash
import sqlite3
from dash import dcc, html, callback, Input, Output, State, MATCH
import dash_bootstrap_components as dbc
import plotly.graph_objects as go
import plotly.express as px
from datetime import datetime
import pandas as pd
import logging
import json
from ai_workflow import generate_feedback
from database.database import DatabaseManager

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def create_comprehensive_quiz_results(quiz_results, evaluation, feedback, questions_metadata, passed, chapter_key, user_id=None):
    """
    FIXED: Create comprehensive quiz results with proper error handling and data validation
    """
    # Ensure user_id is available
    if not user_id:
        if hasattr(quiz_results, 'get') and quiz_results.get('user_id'):
            user_id = quiz_results['user_id']
        elif isinstance(quiz_results, dict) and 'user_data' in quiz_results:
            user_data = quiz_results['user_data']
            if isinstance(user_data, dict):
                user_id = user_data.get('user_id')
    
    # Add user_id to data structures
    if user_id:
        if isinstance(quiz_results, dict):
            quiz_results['user_id'] = user_id
        if isinstance(evaluation, dict):
            evaluation['user_id'] = user_id
        if isinstance(feedback, dict):
            feedback['user_id'] = user_id

    score = evaluation.get('score', 0) if isinstance(evaluation, dict) else 0
    total = evaluation.get('total', 0) if isinstance(evaluation, dict) else 0
    percentage = evaluation.get('percentage', 0) if isinstance(evaluation, dict) else 0
    time_taken = quiz_results.get('time_taken', 0) if isinstance(quiz_results, dict) else 0
    
    # Update chapter progress if quiz is passed
    if passed and user_id:
        update_chapter_progress(chapter_key, quiz_results, evaluation)
    
    return html.Div([
        # Main results header
        create_quiz_results_header(score, total, percentage, time_taken, passed, chapter_key),
        
        # Performance dashboard
        create_performance_dashboard(evaluation, feedback, questions_metadata, quiz_results),
        
        # AI-powered insights section
        create_ai_insights_section(feedback, evaluation, passed),
        
        # Study tips and strategies section
        create_study_tips_section(feedback),
        
        # Detailed question review with proper data
        create_question_review_section(questions_metadata, quiz_results),
        
        # Enhanced next steps with AI recommendations
        create_enhanced_next_steps_section(quiz_results, feedback, passed, chapter_key),
        
        # Feedback modal for detailed analysis
        create_detailed_feedback_modal(quiz_results, evaluation, feedback, passed, chapter_key)
    ], className="container-fluid", style={
        'backgroundColor': '#f5f7fa',
        'minHeight': '100vh',
        'padding': '2rem',
        'fontFamily': 'Inter, sans-serif'
    })

def safe_list_to_text(items, max_items=3, default_text="No items available"):
    """
    FIXED: Safely convert list items to text, filtering out None/False values
    """
    if not items or not isinstance(items, (list, tuple)):
        return default_text
    
    # Filter out None, False, empty strings, and convert to strings
    valid_items = []
    for item in items:
        if item and str(item).strip():  # Filters out None, False, empty strings
            valid_items.append(str(item).strip())
    
    if not valid_items:
        return default_text
    
    # Limit to max_items and join
    limited_items = valid_items[:max_items]
    return ', '.join(limited_items)

def create_study_tips_section(feedback):
    """Create study tips and strategies section from AI feedback"""
    study_tips = feedback.get('study_tips', [])
    study_strategies = feedback.get('study_strategies', [])
    
    # Combine study tips and strategies
    all_tips = []
    
    for tip in study_tips:
        if isinstance(tip, dict):
            all_tips.append({
                'title': tip.get('title', 'Study Tip'),
                'description': tip.get('description', ''),
                'category': tip.get('category', 'general'),
                'icon': get_study_tip_icon(tip.get('category', 'general'))
            })
        elif isinstance(tip, str):
            all_tips.append({
                'title': tip,
                'description': 'Helpful study strategy',
                'category': 'general',
                'icon': 'fas fa-lightbulb'
            })
    
    for strategy in study_strategies:
        if isinstance(strategy, dict):
            all_tips.append({
                'title': strategy.get('title', 'Study Strategy'),
                'description': strategy.get('description', ''),
                'category': strategy.get('category', 'technique'),
                'icon': get_study_tip_icon(strategy.get('category', 'technique'))
            })
        elif isinstance(strategy, str):
            all_tips.append({
                'title': strategy,
                'description': 'Effective learning technique',
                'category': 'technique',
                'icon': 'fas fa-brain'
            })
    
    if not all_tips:
        return html.Div()
    
    # Group tips by category
    categorized_tips = {}
    for tip in all_tips:
        category = tip['category']
        if category not in categorized_tips:
            categorized_tips[category] = []
        categorized_tips[category].append(tip)
    
    tip_sections = []
    category_colors = {
        'general': '#6366f1',
        'technique': '#8b5cf6',
        'memory': '#ec4899',
        'time_management': '#f59e0b',
        'practice': '#10b981',
        'review': '#3b82f6'
    }
    
    for category, tips in categorized_tips.items():
        color = category_colors.get(category, '#6b7280')
        
        tip_cards = []
        for tip in tips[:4]:  # Limit to 4 tips per category
            tip_cards.append(
                html.Li([
                    html.Div([
                        html.I(className=tip['icon'], style={
                            'color': color,
                            'fontSize': '1.5rem',
                            'marginRight': '1rem',
                            'minWidth': '2rem'
                        }),
                        html.Div([
                            html.H6(tip['title'], style={
                                'color': '#1f2937',
                                'marginBottom': '0.25rem',
                                'fontWeight': '600',
                                'fontSize': '1rem'
                            }),
                            html.P(tip['description'], style={
                                'color': '#6b7280',
                                'fontSize': '0.9rem',
                                'marginBottom': '0',
                                'lineHeight': '1.4'
                            })
                        ], style={'flex': '1'})
                    ], className="d-flex align-items-start")
                ], className="mb-3", style={
                    'padding': '1rem',
                    'background': '#ffffff',
                    'borderRadius': '8px',
                    'border': f'1px solid {color}20',
                    'listStyle': 'none'
                })
            )
        
        tip_sections.append(
            html.Div([
                html.H6([
                    html.I(className="fas fa-tag me-2", style={'color': color}),
                    category.replace('_', ' ').title()
                ], className="mb-3", style={'color': '#1f2937', 'fontWeight': '600'}),
                html.Ul(tip_cards, className="list-unstyled")
            ], className="col-md-6 mb-4")
        )
    
    return html.Div([
        html.Hr(style={'margin': '2rem 0', 'border': 'none', 'height': '1px', 'background': '#e5e7eb'}),
        html.H4([
            html.I(className="fas fa-graduation-cap me-2", style={'color': '#8b5cf6'}),
            "Personalized Study Tips & Strategies"
        ], className="mb-4", style={'color': '#1f2937', 'fontWeight': '600'}),
        html.Div(tip_sections, className="row")
    ]) if tip_sections else html.Div()

def get_study_tip_icon(category):
    """Get appropriate icon for study tip category (Font Awesome 6)"""
    icons = {
        'general': 'fa-solid fa-lightbulb',
        'technique': 'fa-solid fa-brain',
        'memory': 'fa-solid fa-book',
        'time_management': 'fa-solid fa-clock',
        'practice': 'fa-solid fa-dumbbell',
        'review': 'fa-solid fa-rotate-right',
        'focus': 'fa-solid fa-eye',
        'organization': 'fa-solid fa-sort',
        'motivation': 'fa-solid fa-fire'
    }
    return icons.get(category, 'fa-solid fa-lightbulb')

def update_chapter_progress(chapter_key, quiz_results, evaluation):
    """Update chapter progress in database when quiz is passed"""
    try:
        course_id, chapter_id = chapter_key.rsplit('_', 1)
        db = DatabaseManager()
        user_id = quiz_results.get('user_id')
        
        if not user_id:
            logger.error("No user_id found in quiz_results")
            return
        
        progress = db.get_user_progress(user_id) or {}
        course_progress = progress.get(course_id, {})
        chapter_progress = course_progress.get(chapter_id, {})
        
        # Mark current chapter as completed
        chapter_progress['is_completed'] = True
        chapter_progress['is_unlocked'] = True
        chapter_progress['score'] = evaluation.get('percentage', 0)
        
        # Unlock next chapter if it exists
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
            result = cursor.fetchone()
            if result:
                course_data = json.loads(result[0])
                chapters = course_data.get('chapters', [])
                current_idx = next((i for i, ch in enumerate(chapters) if ch['id'] == chapter_id), -1)
                
                if current_idx != -1 and current_idx + 1 < len(chapters):
                    next_chapter_id = chapters[current_idx + 1]['id']
                    course_progress.setdefault(next_chapter_id, {})['is_unlocked'] = True
        
        progress[course_id] = course_progress
        db.update_progress(
            user_id=user_id,
            course_id=course_id,
            chapter_id=chapter_id,
            score=evaluation.get('percentage', 0),
            is_completed=True,
            progress_data=chapter_progress
        )
        logger.info(f"Updated progress for user {user_id}, course {course_id}, chapter {chapter_id}")
        
    except Exception as e:
        logger.error(f"Error updating chapter progress: {str(e)}")

def create_quiz_results_header(score, total, percentage, time_taken, passed, chapter_key):
    """Create modern results header with key metrics"""
    minutes, seconds = divmod(time_taken, 60)
    time_str = f"{minutes}m {seconds}s" if minutes > 0 else f"{seconds}s"
    
    primary_color = '#22c55e' if passed else '#ef4444'
    secondary_color = '#f0fdf4' if passed else '#fef2f2'
    icon_class = 'fas fa-trophy' if passed else 'fas fa-redo'
    status_text = 'Congratulations! You Passed!' if passed else 'Keep Learning - Try Again!'
    
    course_id, chapter_id = chapter_key.rsplit('_', 1)
    db = DatabaseManager()
    course_title, chapter_title = get_course_chapter_titles(db, course_id, chapter_id)
    
    return html.Div([
        html.Nav([
            html.Ol([
                html.Li(dcc.Link("Courses", href="/courses", className="text-decoration-none text-dark"), 
                       className="breadcrumb-item"),
                html.Li(course_title or "Course", className="breadcrumb-item text-dark"),
                html.Li(chapter_title or "Chapter", className="breadcrumb-item text-dark"),
                html.Li("Quiz Results", className="breadcrumb-item active")
            ], className="breadcrumb bg-transparent mb-4")
        ]),
        html.Div([
            html.Div([
                html.H1(f"{percentage:.0f}%", 
                       className="display-3 fw-bold mb-2",
                       style={
                           'color': primary_color,
                           'fontSize': '4.5rem',
                           'animation': 'pulse 1.5s ease-in-out'
                       }),
                html.H4(f"{score}/{total} Correct", 
                       className="text-muted mb-3"),
                html.Div([
                    html.I(className=icon_class, 
                          style={'fontSize': '2.5rem', 'marginRight': '1rem', 'color': primary_color}),
                    html.Span(status_text, 
                             className="fw-bold",
                             style={'fontSize': '1.8rem', 'color': primary_color})
                ], className="d-flex align-items-center justify-content-center mb-4"),
                html.Div([
                    html.Div([
                        html.I(className="fas fa-clock", style={'color': '#3b82f6', 'marginRight': '0.5rem'}),
                        html.Span(f"Time: {time_str}", style={'fontWeight': '600'})
                    ], className="me-4"),
                    html.Div([
                        html.I(className="fas fa-target", style={'color': '#8b5cf6', 'marginRight': '0.5rem'}),
                        html.Span("Passing: 70%", style={'fontWeight': '600'})
                    ])
                ], className="d-flex justify-content-center")
            ], className="col-12 text-center")
        ], className="row")
    ], className="bg-white rounded-lg shadow-lg p-5 mb-5",
    style={
        'borderLeft': f'5px solid {primary_color}',
        'background': f'linear-gradient(135deg, white 0%, {secondary_color} 100%)',
        'borderRadius': '12px',
        'boxShadow': '0 10px 20px rgba(0,0,0,0.1)'
    })

def create_performance_dashboard(evaluation, feedback, questions_metadata, quiz_results):
    """Create interactive performance dashboard"""
    topics_breakdown = evaluation.get('topics_breakdown', {})
    
    score_chart = create_radial_progress_chart(evaluation.get('percentage', 0))
    topic_chart = create_topic_performance_chart(topics_breakdown)
    difficulty_chart = create_difficulty_analysis_chart(questions_metadata)
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-chart-bar me-2", style={'color': '#3b82f6'}),
            "Performance Overview"
        ], className="mb-4 fw-bold", style={'color': '#1f2937'}),
        html.Div([
            html.Div([
                dcc.Graph(figure=score_chart, config={'displayModeBar': False}),
                html.P("Overall Score", className="text-center text-muted mt-2")
            ], className="col-md-4"),
            html.Div([
                dcc.Graph(figure=topic_chart, config={'displayModeBar': False}),
                html.P("Topic Breakdown", className="text-center text-muted mt-2")
            ], className="col-md-4"),
            html.Div([
                dcc.Graph(figure=difficulty_chart, config={'displayModeBar': False}),
                html.P("Difficulty Analysis", className="text-center text-muted mt-2")
            ], className="col-md-4")
        ], className="row")
    ], className="bg-white rounded-lg shadow-lg p-5 mb-5", style={
        'borderRadius': '12px',
        'boxShadow': '0 10px 20px rgba(0,0,0,0.1)'
    })

def create_radial_progress_chart(percentage):
    """Create a radial progress chart for overall score"""
    return go.Figure(
        go.Pie(
            values=[percentage, 100 - percentage],
            hole=0.75,
            marker=dict(
                colors=[
                    '#22c55e' if percentage >= 70 else '#ef4444',
                    '#f3f4f6'
                ],
                line=dict(color='#ffffff', width=1.5)
            ),
            textinfo='none',
            hoverinfo='none',
            sort=False
        )
    ).update_layout(
        annotations=[{
            'text': f"{percentage:.0f}%",
            'x': 0.5,
            'y': 0.5,
            'font': {
                'size': 26,
                'color': '#111827',
                'family': 'Inter, -apple-system, BlinkMacSystemFont, sans-serif'
            },
            'showarrow': False
        }],
        title={
            'text': "Overall Score",
            'font': {
                'size': 16,
                'color': '#111827',
                'family': 'Inter, sans-serif'
            },
            'y': 0.9,
            'x': 0.5,
            'xanchor': 'center'
        },
        width=300,
        height=250,
        margin={'t': 40, 'b': 20, 'l': 20, 'r': 20},
        paper_bgcolor="rgba(255,255,255,0.95)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        font={'color': "#111827", 'family': 'Inter, sans-serif'},
        template='none',
        hovermode=False
    )

def create_topic_performance_chart(topics_breakdown):
    """Create bar chart for topic-wise performance"""
    if not topics_breakdown:
        return px.bar(title="No topic data available").update_layout(
            title={
                'text': "No Topic Data Available",
                'font': {
                    'size': 18,
                    'color': '#111827',
                    'family': 'Inter, sans-serif'
                },
                'y': 0.95,
                'x': 0.5,
                'xanchor': 'center'
            },
            width=400,
            height=280,
            margin={'t': 50, 'b': 30, 'l': 30, 'r': 30},
            paper_bgcolor="rgba(255,255,255,0.95)",
            plot_bgcolor="rgba(0,0,0,0)",
            font={'color': '#111827', 'family': 'Inter, sans-serif'},
            template='none'
        )

    df = pd.DataFrame([
        {'Topic': topic, 'Percentage': data['percentage'], 'Correct': data['correct'], 'Total': data['total']}
        for topic, data in topics_breakdown.items()
    ])

    fig = px.bar(
        df,
        x='Topic',
        y='Percentage',
        text=[f"{row['Correct']}/{row['Total']}" for _, row in df.iterrows()],
        color='Percentage',
        color_continuous_scale=['#ef4444', '#f59e0b', '#22c55e'],
        range_color=[0, 100]
    )

    fig.update_traces(
        textposition='outside',
        textfont={'size': 12, 'color': '#111827', 'family': 'Inter, sans-serif'},
        marker=dict(line=dict(color='#ffffff', width=1.5))
    )
    
    fig.update_layout(
        title={
            'text': "Topic Performance",
            'font': {
                'size': 18,
                'color': '#111827',
                'family': 'Inter, sans-serif'
            },
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center'
        },
        xaxis_title={
            'text': "Topics",
            'font': {'size': 14, 'color': '#111827'}
        },
        yaxis_title={
            'text': "Score (%)",
            'font': {'size': 14, 'color': '#111827'}
        },
        width=400,
        height=280,
        margin={'t': 50, 'b': 80, 'l': 50, 'r': 50},
        paper_bgcolor="rgba(255,255,255,0.95)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': '#111827', 'family': 'Inter, sans-serif'},
        xaxis=dict(
            tickangle=45,
            tickfont={'size': 12}
        ),
        yaxis=dict(
            range=[0, 110],
            gridcolor='rgba(209,213,219,0.5)',
            gridwidth=1
        ),
        showlegend=False,
        template='none',
        hovermode='x unified'
    )
    return fig

def create_difficulty_analysis_chart(questions_metadata):
    """
    COMPLETELY FIXED: Create difficulty analysis chart with proper data handling
    """
    if not questions_metadata:
        return create_empty_difficulty_chart("No Data Available")

    # FIXED: Properly count difficulty performance using the corrected data structure
    difficulty_stats = {'Easy': {'correct': 0, 'total': 0}, 
                       'Medium': {'correct': 0, 'total': 0}, 
                       'Hard': {'correct': 0, 'total': 0}}
    
    for q in questions_metadata:
        # Normalize difficulty - questions_metadata now contains detailed_results structure
        diff = str(q.get('difficulty', 'Medium')).strip().capitalize()
        if diff.lower() == 'intermediate':
            diff = 'Medium'
        if diff not in difficulty_stats:
            diff = 'Medium'  # Default fallback
        
        difficulty_stats[diff]['total'] += 1
        
        # FIXED: Check if answer is correct using the is_correct field from detailed_results
        is_correct = q.get('is_correct', False)
        if is_correct:
            difficulty_stats[diff]['correct'] += 1

    # Filter out difficulties with no questions
    filtered_stats = {diff: stats for diff, stats in difficulty_stats.items() if stats['total'] > 0}
    
    if not filtered_stats:
        return create_empty_difficulty_chart("No Valid Data")

    # Calculate percentages for display
    df = pd.DataFrame([
        {
            'Difficulty': diff, 
            'Percentage': (stats['correct'] / stats['total'] * 100) if stats['total'] > 0 else 0,
            'Label': f"{stats['correct']}/{stats['total']}"
        }
        for diff, stats in filtered_stats.items()
    ])

    # Create pie chart
    fig = px.pie(
        df,
        names='Difficulty',
        values='Percentage',
        color='Difficulty',
        color_discrete_map={'Easy': '#22c55e', 'Medium': '#f59e0b', 'Hard': '#ef4444'},
        title="Performance by Difficulty"
    )

    # Update traces for better display
    fig.update_traces(
        textinfo='percent+label',
        textfont={'size': 14, 'color': '#111827', 'family': 'Inter, sans-serif'},
        marker=dict(line=dict(color='#ffffff', width=1.5)),
        pull=[0.05, 0.05, 0.05],  # Slightly separate slices
        hovertemplate='<b>%{label}</b><br>Score: %{value:.1f}%<br>Questions: %{text}<extra></extra>'
    )
    
    # Update layout
    fig.update_layout(
        title={
            'text': "Performance by Difficulty",
            'font': {
                'size': 18,
                'color': '#111827',
                'family': 'Inter, sans-serif'
            },
            'y': 0.95,
            'x': 0.5,
            'xanchor': 'center'
        },
        width=300,
        height=280,
        margin={'t': 50, 'b': 30, 'l': 30, 'r': 30},
        paper_bgcolor="rgba(255,255,255,0.95)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={'color': '#111827', 'family': 'Inter, sans-serif'},
        showlegend=True,
        legend=dict(
            orientation='h',
            yanchor='bottom',
            y=-0.2,
            xanchor='center',
            x=0.5,
            font={'size': 12}
        ),
        template='none',
        hovermode='closest'
    )
    
    return fig

def create_empty_difficulty_chart(message):
    """Helper function to create empty difficulty chart"""
    return go.Figure().add_annotation(
        text=message,
        x=0.5, y=0.5,
        xref="paper", yref="paper",
        showarrow=False,
        font={'size': 16, 'color': '#6b7280'}
    ).update_layout(
        title={
            'text': "Performance by Difficulty",
            'font': {'size': 18, 'color': '#111827'},
            'y': 0.95, 'x': 0.5, 'xanchor': 'center'
        },
        width=300, height=280,
        margin={'t': 50, 'b': 30, 'l': 30, 'r': 30},
        paper_bgcolor="rgba(255,255,255,0.95)",
        template='none'
    )

def create_ai_insights_section(feedback, evaluation, passed):
    """FIXED: Create comprehensive AI-generated insights section with proper data validation"""
    
    def safe_get_list(data, key, default=None):
        if not isinstance(data, dict):
            return default or []
        value = data.get(key, default or [])
        if not isinstance(value, list):
            return [str(value)] if value else []
        return [str(item) for item in value if item and str(item).strip()]

    def safe_get_text(data, key, default="No information available"):
        if not isinstance(data, dict):
            return default
        value = data.get(key, default)
        return str(value) if value else default

    strengths = safe_get_list(feedback, 'strengths', ['Good understanding demonstrated'])
    improvements = safe_get_list(feedback, 'improvements', ['Continue practicing'])
    recommendations = safe_get_list(feedback, 'recommendations', ['Keep up the good work'])
    insights_text = safe_get_text(feedback, 'insights', 'You are making progress in your learning journey.')

    main_insights = [
        {
            'type': 'strength',
            'icon': 'fas fa-thumbs-up',
            'color': '#22c55e',
            'title': 'Strengths Identified',
            'content': strengths[:3]
        },
        {
            'type': 'improvement',
            'icon': 'fas fa-target',
            'color': '#f59e0b',
            'title': 'Areas for Improvement',
            'content': improvements[:3]
        },
        {
            'type': 'recommendation',
            'icon': 'fas fa-lightbulb',
            'color': '#3b82f6',
            'title': 'Personalized Recommendations',
            'content': recommendations[:3]
        },
        {
            'type': 'insight',
            'icon': 'fas fa-chart-area',
            'color': '#8b5cf6',
            'title': 'Overall Insights',
            'content': [insights_text]
        }
    ]

    insight_cards = []
    for insight in main_insights:
        content_items = insight['content'] if insight['content'] else ['No information available']
        
        if len(content_items) == 1:
            content_elem = html.P(
                content_items[0],
                style={
                    'margin': '0',
                    'color': '#374151',
                    'fontSize': '0.95rem',
                    'lineHeight': '1.6',
                    'minHeight': '80px'
                }
            )
        else:
            content_elem = html.Ul([
                html.Li(item, style={
                    'marginBottom': '0.5rem',
                    'color': '#374151',
                    'fontSize': '0.95rem',
                    'lineHeight': '1.6'
                }) for item in content_items
            ], style={'paddingLeft': '1.25rem', 'margin': '0', 'minHeight': '80px'})

        insight_cards.append(
            html.Div([
                html.I(className=insight['icon'], style={
                    'fontSize': '2rem',
                    'color': insight['color'],
                    'marginBottom': '0.75rem'
                }),
                html.H6(insight['title'], style={
                    'color': insight['color'],
                    'marginBottom': '0.75rem',
                    'fontWeight': '600',
                    'fontSize': '1.1rem',
                    'fontFamily': 'Inter, sans-serif'
                }),
                content_elem
            ], className="p-4 d-flex flex-column", style={
                'background': '#ffffff',
                'border': f"1px solid {insight['color']}20",
                'borderRadius': '12px',
                'boxShadow': '0 4px 12px rgba(0,0,0,0.08)',
                'height': '220px',
                'width': '100%',
                'maxWidth': '300px'
            })
        )

    return html.Div([
        html.H4([
            html.I(className="fas fa-robot me-2", style={'color': '#3b82f6', 'fontSize': '1.5rem'}),
            "AI-Powered Insights"
        ], className="mb-4 fw-bold", style={
            'color': '#111827',
            'fontSize': '1.5rem',
            'fontFamily': 'Inter, sans-serif'
        }),
        html.Div(insight_cards, className="row row-cols-1 row-cols-md-4 g-4", style={
            'display': 'flex',
            'flexWrap': 'wrap',
            'justifyContent': 'center',
            'gap': '1.5rem'
        }),
        create_resources_section(feedback),
        create_learning_path_section(feedback, passed)
    ], className="bg-transparent p-0 mb-5", style={
        'padding': '1.5rem',
        'background': 'rgba(255,255,255,0.95)',
        'borderRadius': '12px',
        'boxShadow': '0 4px 12px rgba(0,0,0,0.05)'
    })

def create_resources_section(feedback):
    """Create resources section from AI feedback"""
    resources = feedback.get('resources', [])
    study_materials = feedback.get('study_materials', [])
    
    all_resources = []
    
    for resource in resources:
        if isinstance(resource, dict):
            all_resources.append({
                'title': resource.get('title', 'Resource'),
                'description': resource.get('description', ''),
                'url': resource.get('url', '#'),
                'type': resource.get('type', 'general'),
                'icon': get_resource_icon(resource.get('type', 'general'))
            })
        elif isinstance(resource, str):
            all_resources.append({
                'title': resource,
                'description': 'Recommended study material',
                'url': '#',
                'type': 'general',
                'icon': 'fas fa-book'
            })
    
    for material in study_materials:
        if isinstance(material, dict):
            all_resources.append({
                'title': material.get('title', 'Study Material'),
                'description': material.get('description', ''),
                'url': material.get('url', '#'),
                'type': 'study',
                'icon': 'fas fa-graduation-cap'
            })
        elif isinstance(material, str):
            all_resources.append({
                'title': material,
                'description': 'Additional study material',
                'url': '#',
                'type': 'study',
                'icon': 'fas fa-graduation-cap'
            })
    
    if not all_resources:
        return html.Div()
    
    resource_cards = []
    for resource in all_resources[:6]:
        resource_cards.append(
            html.Div([
                html.Div([
                    html.I(className=resource['icon'], style={
                        'fontSize': '2rem', 
                        'color': '#6366f1',
                        'marginBottom': '1rem'
                    }),
                    html.H6(resource['title'], style={
                        'color': '#1f2937',
                        'marginBottom': '0.5rem',
                        'fontWeight': '600',
                        'fontSize': '1rem'
                    }),
                    html.P(resource['description'], style={
                        'color': '#6b7280',
                        'fontSize': '0.9rem',
                        'marginBottom': '1rem',
                        'lineHeight': '1.4',
                        'display': '-webkit-box',
                        'WebkitLineClamp': '3',
                        'WebkitBoxOrient': 'vertical',
                        'overflow': 'hidden'
                    }),
                    html.Div([
                        dbc.Button([
                            html.I(className="fas fa-external-link-alt me-2", style={'fontSize': '0.8rem'}),
                            "Access Resource"
                        ], 
                        href=resource['url'] if resource['url'] != '#' else '#',
                        target="_blank" if resource['url'] != '#' else "_self",
                        color="outline-primary", 
                        size="sm",
                        disabled=resource['url'] == '#',
                        style={'fontSize': '0.85rem'})
                    ], className="mt-auto")
                ], className="d-flex flex-column h-100")
            ], className="col-md-4 mb-4")
        )
    
    return html.Div([
        html.Hr(style={'margin': '2rem 0', 'border': 'none', 'height': '1px', 'background': '#e5e7eb'}),
        html.H5([
            html.I(className="fas fa-book-open me-2", style={'color': '#6366f1'}),
            "Recommended Resources"
        ], className="mb-4", style={'color': '#1f2937', 'fontWeight': '600'}),
        html.Div(resource_cards, className="row")
    ]) if resource_cards else html.Div()

def create_learning_path_section(feedback, passed):
    """Create learning path section from AI feedback with enhanced styling and proper data handling"""
    learning_path = feedback.get('learning_path', [])
    next_steps = feedback.get('next_steps', [])
    
    # Combine learning path and next steps, handling both dict and string formats
    all_steps = []
    
    for step in learning_path:
        if isinstance(step, dict):
            all_steps.append({
                'title': step.get('title', 'Learning Step'),
                'description': step.get('description', ''),
                'priority': step.get('priority', 'medium').lower(),
                'estimated_time': step.get('estimated_time', ''),
                'benefit': step.get('benefit', 'Enhance your understanding'),
                'type': 'path'
            })
        elif isinstance(step, str) and step.strip():
            all_steps.append({
                'title': step,
                'description': 'Recommended learning activity',
                'priority': 'medium',
                'estimated_time': '',
                'benefit': 'Build your skills',
                'type': 'path'
            })
    
    for step in next_steps:
        if isinstance(step, dict):
            all_steps.append({
                'title': step.get('title', 'Next Step'),
                'description': step.get('description', ''),
                'priority': step.get('priority', 'high').lower(),
                'estimated_time': step.get('estimated_time', ''),
                'benefit': step.get('benefit', 'Progress in your learning'),
                'type': 'next'
            })
        elif isinstance(step, str) and step.strip():
            all_steps.append({
                'title': step,
                'description': 'Recommended next action',
                'priority': 'high',
                'estimated_time': '',
                'benefit': 'Move forward in your learning journey',
                'type': 'next'
            })
    
    if not all_steps:
        return html.Div([
            html.H5([
                html.I(className="fas fa-route me-2", style={'color': '#8b5cf6'}),
                "Personalized Learning Path"
            ], className="mb-4", style={'color': '#1f2937', 'fontWeight': '600'}),
            html.P("No learning path steps available at this time.", style={'color': '#6b7280'})
        ])

    # Sort by priority and type
    priority_order = {'high': 1, 'medium': 2, 'low': 3}
    all_steps.sort(key=lambda x: (priority_order.get(x['priority'], 2), x['type']))
    
    # Create card-based layout for steps
    step_cards = []
    for step in all_steps[:6]:  # Limit to 6 steps
        priority_color = {
            'high': '#ef4444',
            'medium': '#f59e0b',
            'low': '#10b981'
        }.get(step['priority'], '#6b7280')
        
        priority_icon = {
            'high': 'fas fa-exclamation-circle',
            'medium': 'fas fa-clock',
            'low': 'fas fa-info-circle'
        }.get(step['priority'], 'fas fa-circle')
        
        step_cards.append(
            html.Div([
                html.Div([
                    html.I(className=priority_icon, style={
                        'fontSize': '2rem',
                        'color': priority_color,
                        'marginBottom': '1rem'
                    }),
                    html.H6(step['title'], style={
                        'color': '#1f2937',
                        'marginBottom': '0.5rem',
                        'fontWeight': '600',
                        'fontSize': '1rem'
                    }),
                    html.P(step['description'], style={
                        'color': '#6b7280',
                        'fontSize': '0.9rem',
                        'marginBottom': '1rem',
                        'lineHeight': '1.4',
                        'display': '-webkit-box',
                        'WebkitLineClamp': '3',
                        'WebkitBoxOrient': 'vertical',
                        'overflow': 'hidden'
                    }),
                    html.P(f"Benefit: {step['benefit']}", style={
                        'color': '#374151',
                        'fontSize': '0.85rem',
                        'marginBottom': '1rem',
                        'fontStyle': 'italic'
                    }) if step['benefit'] else html.Span(),
                    html.Div([
                        html.Span([
                            html.I(className="fas fa-flag me-1", style={'fontSize': '0.8rem'}),
                            step['priority'].title()
                        ], className="badge me-2", style={
                            'backgroundColor': f"{priority_color}20",
                            'color': priority_color,
                            'fontSize': '0.75rem'
                        }),
                        html.Span([
                            html.I(className="fas fa-clock me-1", style={'fontSize': '0.8rem'}),
                            step['estimated_time'] or 'Variable time'
                        ], className="badge", style={
                            'backgroundColor': '#f3f4f6',
                            'color': '#6b7280',
                            'fontSize': '0.75rem'
                        }) if step['estimated_time'] else html.Span()
                    ], className="mt-auto")
                ], className="d-flex flex-column h-100", style={
                    'padding': '1.5rem',
                    'background': '#ffffff',
                    'borderRadius': '8px',
                    'border': f'1px solid {priority_color}20',
                    'boxShadow': '0 4px 12px rgba(0,0,0,0.08)',
                    'height': '300px'
                })
            ], className="col-md-4 mb-4")
        )
    
    return html.Div([
        html.Hr(style={'margin': '2rem 0', 'border': 'none', 'height': '1px', 'background': '#e5e7eb'}),
        html.H5([
            html.I(className="fas fa-route me-2", style={'color': '#8b5cf6'}),
            "Personalized Learning Path"
        ], className="mb-4", style={'color': '#1f2937', 'fontWeight': '600'}),
        html.Div(step_cards, className="row row-cols-1 row-cols-md-3 g-4")
    ], style={
        'padding': '1.5rem',
        'background': 'rgba(255,255,255,0.95)',
        'borderRadius': '12px',
        'boxShadow': '0 4px 12px rgba(0,0,0,0.05)'
    })

def get_resource_icon(resource_type):
    """Get appropriate icon for resource type"""
    icons = {
        'documentation': 'fas fa-file-alt',
        'video': 'fas fa-play-circle',
        'tutorial': 'fas fa-graduation-cap',
        'article': 'fas fa-newspaper',
        'book': 'fas fa-book',
        'course': 'fas fa-chalkboard-teacher',
        'practice': 'fas fa-dumbbell',
        'quiz': 'fas fa-question-circle',
        'general': 'fas fa-bookmark',
        'study': 'fas fa-graduation-cap'
    }
    return icons.get(resource_type, 'fas fa-bookmark')

def create_question_review_section(questions_metadata, quiz_results):
    """
    COMPLETELY FIXED: Create detailed question review with proper data handling
    """
    if not questions_metadata:
        return html.Div([
            html.H4("Question Review"),
            html.P("No question data available for review.")
        ])

    accordion_items = []
    for i, q in enumerate(questions_metadata):
        question_text = q.get('question', f'Question {i+1}')
        options = q.get('options', [])
        user_answer_text = q.get('user_answer', '')
        user_answer_idx = q.get('user_answer_idx', -1)
        correct_answer_text = q.get('correct_answer', '')
        correct_answer_idx = q.get('correct_answer_idx', -1)
        explanation = q.get('explanation', 'No explanation provided')
        is_correct = q.get('is_correct', False)
        difficulty = q.get('difficulty', 'medium')
        
        if user_answer_text:
            user_display = user_answer_text
        elif isinstance(user_answer_idx, int) and 0 <= user_answer_idx < len(options):
            user_display = options[user_answer_idx]
        else:
            user_display = "No answer provided"
        
        if correct_answer_text:
            correct_display = correct_answer_text
        elif isinstance(correct_answer_idx, int) and 0 <= correct_answer_idx < len(options):
            correct_display = options[correct_answer_idx]
        else:
            correct_display = "Answer not available"
        
        accordion_items.append(
            dbc.AccordionItem([
                html.P(question_text, style={
                    'fontWeight': '500',
                    'color': '#111827',
                    'fontSize': '1.1rem',
                    'marginBottom': '1rem',
                    'fontFamily': 'Inter, sans-serif',
                    'lineHeight': '1.5'
                }),
                html.Div([
                    html.P([
                        html.Span("Your Answer: ", style={
                            'fontWeight': '600',
                            'color': '#111827',
                            'minWidth': '120px',
                            'display': 'inline-block'
                        }),
                        user_display,
                        html.I(
                            className=("fas fa-check ms-2" if is_correct else "fas fa-times ms-2"),
                            style={'color': ('#22c55e' if is_correct else '#ef4444'), 'fontSize': '1rem'}
                        )
                    ], style={
                        'marginBottom': '0.5rem',
                        'color': '#374151',
                        'fontSize': '0.95rem',
                        'background': '#f8fafc',
                        'padding': '0.5rem',
                        'borderRadius': '6px',
                        'border': f"1px solid {'#22c55e' if is_correct else '#ef4444'}20"
                    }),
                    html.P([
                        html.Span("Correct Answer: ", style={
                            'fontWeight': '600',
                            'color': '#111827',
                            'minWidth': '120px',
                            'display': 'inline-block'
                        }),
                        correct_display
                    ], style={
                        'marginBottom': '0.75rem',
                        'color': '#374151',
                        'fontSize': '0.95rem',
                        'background': '#f8fafc',
                        'padding': '0.5rem',
                        'borderRadius': '6px',
                        'border': '1px solid #e5e7eb'
                    }),
                    html.P([
                        html.Span("Explanation: ", style={
                            'fontWeight': '600',
                            'color': '#111827',
                            'minWidth': '120px',
                            'display': 'inline-block',
                            'verticalAlign': 'top'
                        }),
                        html.Span(explanation, style={
                            'display': 'inline-block', 
                            'width': 'calc(100% - 130px)'
                        })
                    ], style={
                        'color': '#374151',
                        'fontSize': '0.95rem',
                        'lineHeight': '1.6',
                        'background': '#f9fafb',
                        'padding': '0.5rem',
                        'borderRadius': '6px',
                        'marginBottom': '0.5rem',
                        'border': '1px solid #e5e7eb'
                    })
                ], style={
                    'padding': '0.75rem',
                    'borderLeft': f"3px solid {'#22c55e' if is_correct else '#ef4444'}",
                    'borderRadius': '6px',
                    'background': '#ffffff'
                })
            ], title=f"Question {i+1} {'✓' if is_correct else '✗'}")
        )

    return html.Div([
        html.H4([
            html.I(className="fas fa-list-ul me-2", style={'color': '#3b82f6', 'fontSize': '1.5rem'}),
            "Question Review"
        ], className="mb-4 fw-bold", style={
            'color': '#111827',
            'fontSize': '1.5rem',
            'fontFamily': 'Inter, sans-serif'
        }),
        dbc.Accordion(accordion_items, start_collapsed=True, style={
            'borderRadius': '8px',
            'overflow': 'hidden',
            'background': '#ffffff',
            'maxWidth': '100%'
        })
    ], className="bg-transparent p-0 mb-5", style={
        'padding': '1.5rem',
        'background': 'rgba(255,255,255,0.95)',
        'borderRadius': '12px',
        'boxShadow': '0 4px 12px rgba(0,0,0,0.08)',
        'maxWidth': '800px',
        'margin': '0 auto'
    })

def safe_get_list(data, key, default=None):
    if not isinstance(data, dict):
        return default or []
    value = data.get(key, default or [])
    if not isinstance(value, list):
        return [str(value)] if value else []
    return [str(item) for item in value if item and str(item).strip()]

def create_enhanced_next_steps_section(quiz_results, feedback, passed, chapter_key):
    """FIXED: Create enhanced next steps with proper dictionary handling"""
    course_id, chapter_id = chapter_key.rsplit('_', 1)
    
    # Get AI-generated next steps with proper error handling
    ai_next_steps = []
    if isinstance(feedback, dict):
        raw_next_steps = feedback.get('next_steps', [])
        raw_learning_path = feedback.get('learning_path', [])
        
        # Process next_steps
        if isinstance(raw_next_steps, list):
            for step in raw_next_steps:
                if isinstance(step, dict):
                    # Extract dictionary values properly
                    ai_next_steps.append({
                        'title': str(step.get('title', 'Next Step')),
                        'description': str(step.get('description', 'Recommended action')),
                        'priority': str(step.get('priority', 'high')).lower(),
                        'action': str(step.get('action', 'Take Action')),
                        'estimated_time': str(step.get('estimated_time', '')),
                        'benefit': str(step.get('benefit', 'Enhance your learning')),
                        'href': step.get('url') or step.get('href') or f"/chapter/{chapter_key}",
                        'color': get_priority_color(str(step.get('priority', 'high')).lower()),
                        'icon': get_step_icon(str(step.get('title', '')))
                    })
                elif isinstance(step, str) and step.strip():
                    # Handle string steps
                    ai_next_steps.append({
                        'title': step.strip(),
                        'description': 'Recommended action based on your performance',
                        'priority': 'high',
                        'action': 'Take Action',
                        'estimated_time': '',
                        'benefit': 'Improve your understanding',
                        'href': f"/chapter/{chapter_key}",
                        'color': '#f59e0b',
                        'icon': 'fas fa-arrow-right'
                    })
        
        # Process learning_path similarly
        if isinstance(raw_learning_path, list):
            for step in raw_learning_path:
                if isinstance(step, dict):
                    ai_next_steps.append({
                        'title': str(step.get('title', 'Learning Step')),
                        'description': str(step.get('description', 'Continue your learning journey')),
                        'priority': str(step.get('priority', 'medium')).lower(),
                        'action': 'Learn More',
                        'estimated_time': str(step.get('estimated_time', '')),
                        'benefit': str(step.get('benefit', 'Build your knowledge')),
                        'href': step.get('url') or step.get('href') or f"/chapter/{chapter_key}",
                        'color': get_priority_color(str(step.get('priority', 'medium')).lower()),
                        'icon': get_step_icon(str(step.get('title', '')))
                    })
                elif isinstance(step, str) and step.strip():
                    ai_next_steps.append({
                        'title': step.strip(),
                        'description': 'Learning activity to improve your skills',
                        'priority': 'medium',
                        'action': 'Start Learning',
                        'estimated_time': '',
                        'benefit': 'Strengthen your understanding',
                        'href': f"/chapter/{chapter_key}",
                        'color': '#3b82f6',
                        'icon': 'fas fa-graduation-cap'
                    })
    
    # Add default steps based on quiz performance
    if passed:
        default_steps = [
            {
                'title': 'Continue to Next Chapter',
                'description': 'You\'ve mastered this material - keep progressing!',
                'action': 'Continue Learning',
                'estimated_time': '',
                'benefit': 'Build on your success',
                'href': f"/courses/{course_id}",
                'color': '#22c55e',
                'icon': 'fas fa-arrow-right',
                'priority': 'high'
            },
            {
                'title': 'Review Chapter Content',
                'description': 'Reinforce your understanding of the concepts',
                'action': 'Review Content',
                'estimated_time': '10-15 minutes',
                'benefit': 'Solidify your knowledge',
                'href': f"/chapter/{chapter_key}",
                'color': '#3b82f6',
                'icon': 'fas fa-book-open',
                'priority': 'medium'
            }
        ]
    else:
        default_steps = [
            {
                'title': 'Review and Retake Quiz',
                'description': 'Study the areas you missed and try the quiz again',
                'action': 'Retry Quiz',
                'estimated_time': '20-30 minutes',
                'benefit': 'Improve your score and understanding',
                'href': f"/quiz/{chapter_key}",
                'color': '#f59e0b',
                'icon': 'fas fa-redo',
                'priority': 'high'
            },
            {
                'title': 'Study Chapter Content',
                'description': 'Review the chapter material thoroughly before retaking',
                'action': 'Study Now',
                'estimated_time': '30-45 minutes',
                'benefit': 'Better preparation for success',
                'href': f"/chapter/{chapter_key}",
                'color': '#3b82f6',
                'icon': 'fas fa-book-open',
                'priority': 'high'
            }
        ]
    
    # Combine AI steps with defaults, ensuring we don't duplicate
    all_steps = []
    if ai_next_steps:
        all_steps.extend(ai_next_steps[:4])  # Limit AI steps to 4
    
    # Add default steps if we don't have enough AI steps
    if len(all_steps) < 2:
        for step in default_steps:
            if len(all_steps) >= 6:  # Maximum 6 total steps
                break
            # Check if similar step already exists
            if not any(s['title'].lower() == step['title'].lower() for s in all_steps):
                all_steps.append(step)
    
    # Sort by priority
    priority_order = {'high': 1, 'medium': 2, 'low': 3}
    all_steps.sort(key=lambda x: priority_order.get(x.get('priority', 'medium'), 2))
    
    # Create step cards with proper HTML structure
    step_cards = []
    for step in all_steps[:6]:  # Maximum 6 steps
        # Ensure href is valid
        href = step.get('href', f"/chapter/{chapter_key}")
        if not href or href == '#':
            href = f"/chapter/{chapter_key}"
        
        # Create the card
        step_card = html.Div([
            html.Div([
                # Icon
                html.I(className=step.get('icon', 'fas fa-arrow-right'), style={
                    'fontSize': '2.5rem', 
                    'color': step.get('color', '#6b7280'), 
                    'marginBottom': '1rem'
                }),
                
                # Title
                html.H6(step.get('title', 'Next Step'), style={
                    'color': '#1f2937', 
                    'marginBottom': '0.75rem', 
                    'fontWeight': '600',
                    'fontSize': '1.1rem',
                    'lineHeight': '1.3'
                }),
                
                # Description
                html.P(step.get('description', 'Take the next step in your learning journey'), style={
                    'color': '#6b7280', 
                    'fontSize': '0.9rem', 
                    'marginBottom': '1rem',
                    'lineHeight': '1.5',
                    'flexGrow': '1'
                }),
                
                # Time and benefit info (if available)
                html.Div([
                    html.Div([
                        html.I(className="fas fa-clock me-1", style={'fontSize': '0.8rem'}),
                        html.Span(step.get('estimated_time', 'Variable time'), style={'fontSize': '0.8rem'})
                    ], className="mb-2 text-muted") if step.get('estimated_time') else html.Div(),
                    
                    html.Div([
                        html.I(className="fas fa-star me-1", style={'fontSize': '0.8rem'}),
                        html.Span(step.get('benefit', ''), style={'fontSize': '0.8rem'})
                    ], className="mb-3 text-muted") if step.get('benefit') else html.Div()
                ]),
                
                # Action button
                html.Div([
                    dcc.Link(
                        dbc.Button([
                            html.I(className="fas fa-arrow-right me-2", style={'fontSize': '0.9rem'}),
                            step.get('action', 'Take Action')
                        ], 
                        color="primary",
                        outline=True, 
                        size="sm", 
                        className="shadow-sm",
                        style={'fontSize': '0.9rem', 'fontWeight': '500'}),
                        href=href,
                        style={'textDecoration': 'none'}
                    )
                ], className="mt-auto")
                
            ], className="d-flex flex-column h-100", style={
                'padding': '1.5rem',
                'background': '#ffffff',
                'borderRadius': '12px',
                'border': f"1px solid {step.get('color', '#e5e7eb')}30",
                'boxShadow': '0 4px 12px rgba(0,0,0,0.08)',
                'height': '320px',
                'transition': 'all 0.2s ease'
            })
        ], className="col-lg-4 col-md-6 mb-4")
        
        step_cards.append(step_card)
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-compass me-3", style={'color': '#3b82f6', 'fontSize': '1.5rem'}),
            "Your Personalized Next Steps"
        ], className="mb-4 fw-bold", style={
            'color': '#1f2937',
            'fontSize': '1.5rem',
            'fontFamily': 'Inter, sans-serif'
        }),
        
        html.P("Based on your quiz performance, here are the recommended actions to continue your learning journey:", 
               className="mb-4 text-muted", style={'fontSize': '1rem'}),
        
        html.Div(step_cards, className="row")
        
    ], className="bg-white rounded-lg shadow-lg p-5 mb-5", style={
        'borderRadius': '12px',
        'boxShadow': '0 4px 12px rgba(0,0,0,0.08)',
        'background': 'linear-gradient(135deg, #ffffff 0%, #f8fafc 100%)'
    })




def get_priority_color(priority):
    """Get color for priority level with fallback"""
    colors = {
        'high': '#ef4444',
        'medium': '#f59e0b', 
        'low': '#10b981'
    }
    return colors.get(str(priority).lower(), '#6b7280')


def get_step_icon(title):
    """Get appropriate icon based on step title"""
    title_lower = str(title).lower()
    if 'review' in title_lower or 'study' in title_lower:
        return 'fas fa-book-open'
    elif 'practice' in title_lower or 'exercise' in title_lower:
        return 'fas fa-dumbbell'
    elif 'retake' in title_lower or 'retry' in title_lower:
        return 'fas fa-redo'
    elif 'next' in title_lower or 'continue' in title_lower:
        return 'fas fa-arrow-right'
    elif 'resource' in title_lower or 'material' in title_lower:
        return 'fas fa-folder-open'
    elif 'help' in title_lower or 'support' in title_lower:
        return 'fas fa-question-circle'
    elif 'order' in title_lower or 'operations' in title_lower:
        return 'fas fa-calculator'
    else:
        return 'fas fa-target'

def create_detailed_feedback_modal(quiz_results, evaluation, feedback, passed, chapter_key):
    """Create detailed feedback modal with AI insights"""
    course_id, chapter_id = chapter_key.rsplit('_', 1)
    return dbc.Modal([
        dbc.ModalHeader([
            html.H4([
                html.I(className=("fas fa-trophy me-2" if passed else "fas fa-chart-line me-2"),
                       style={'color': ('#22c55e' if passed else '#f59e0b')}),
                "Detailed Quiz Analysis"
            ])
        ]),
        dbc.ModalBody([
            create_performance_dashboard(evaluation, feedback, quiz_results.get('questions_metadata', []), quiz_results),
            create_ai_insights_section(feedback, evaluation, passed),
            create_question_review_section(quiz_results.get('questions_metadata', []), quiz_results)
        ], style={'maxHeight': '70vh', 'overflowY': 'auto'}),
        dbc.ModalFooter([
            dcc.Link(
                dbc.Button("Close", color="outline-secondary", size="lg", className="shadow-sm"),
                href=f"/course/{course_id}",
                style={'textDecoration': 'none'}
            )
        ])
    ],
    id={'type': 'feedback-modal', 'chapter': chapter_key},
    is_open=False,
    size="xl",
    backdrop="static",
    className="shadow-lg",
    style={'borderRadius': '12px'}
    )

def get_course_chapter_titles(db, course_id, chapter_id):
    """Fetch course and chapter titles from database"""
    try:
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            result = cursor.fetchone()
            if not result:
                logger.error(f"Course {course_id} not found")
                return None, None
            course_title, course_data = result
            course_data = json.loads(course_data)
            chapter = next((ch for ch in course_data['chapters'] if ch['id'] == chapter_id), None)
            return course_title, chapter.get('title') if chapter else None
    except Exception as e:
        logger.error(f"Error fetching course/chapter titles: {str(e)}")
        return None, None

@callback(
    Output({'type': 'feedback-modal', 'chapter': MATCH}, "is_open"),
    Input({'type': 'view-detailed-feedback', 'chapter': MATCH}, "n_clicks"),
    State({'type': 'feedback-modal', 'chapter': MATCH}, "is_open"),
    prevent_initial_call=True
)
def toggle_feedback_modal(n_clicks, is_open):
    return not is_open if n_clicks else is_open

def generate_fallback_feedback(evaluation):
    """FIXED: Generate fallback feedback with proper data types for Dash"""
    percentage = evaluation.get('percentage', 0) if isinstance(evaluation, dict) else 0
    topics = evaluation.get('topics_breakdown', {}) if isinstance(evaluation, dict) else {}

    if not isinstance(topics, dict):
        topics = {}

    weak_topics = []
    strong_topics = []
    
    for topic, data in topics.items():
        if isinstance(data, dict):
            topic_percentage = data.get('percentage', 0)
            if topic_percentage < 70:
                weak_topics.append(str(topic))
            elif topic_percentage >= 80:
                strong_topics.append(str(topic))

    if percentage >= 90:
        strengths = [
            "Excellent understanding of the material",
            "Strong problem-solving skills",
            "Ready for advanced topics"
        ]
        improvements = [
            "Continue with advanced topics",
            "Challenge yourself with real-world applications"
        ]
        recommendations = [
            "You're ready for the next chapter",
            "Consider exploring related advanced topics"
        ]
        insights = "Outstanding performance! You have mastered this chapter's concepts."
        learning_path = [
            "Continue to the next chapter",
            "Review any weak areas periodically",
            "Apply knowledge in practice exercises"
        ]
        next_steps = [
            "Proceed to next chapter",
            "Complete practice problems",
            "Monitor progress"
        ]
    elif percentage >= 80:
        strengths = [
            "Good grasp of fundamental concepts",
            "Solid performance overall",
            "Strong foundation established"
        ]
        improvements = [
            "Review any missed concepts",
            "Practice more complex problems"
        ]
        recommendations = [
            "Proceed to next chapter",
            "Review specific areas where you missed questions"
        ]
        insights = "Strong performance! You're ready to move forward with minor review."
        learning_path = [
            "Continue to the next chapter",
            "Review any weak areas periodically",
            "Apply knowledge in practice exercises"
        ]
        next_steps = [
            "Proceed to next chapter",
            "Complete practice problems",
            "Monitor progress"
        ]
    elif percentage >= 70:
        strengths = [
            "Basic understanding demonstrated",
            "Meeting minimum requirements",
            "Ready to advance with review"
        ]
        improvements = [
            "Strengthen understanding of key concepts",
            "Practice more problems",
            f"Focus on: {safe_list_to_text(weak_topics, 2, 'key concepts')}"
        ]
        recommendations = [
            "Review chapter material",
            "You can proceed but consider additional practice"
        ]
        insights = "You're on the right track. Some additional study will help solidify your understanding."
        learning_path = [
            "Review chapter material",
            "Complete additional practice problems",
            "Proceed with caution"
        ]
        next_steps = [
            "Review chapter content",
            "Practice problems",
            "Monitor progress"
        ]
    else:
        strengths = [
            "Showing effort in learning",
            "Some concepts understood",
            "Building foundation"
        ]
        improvements = [
            "Review fundamental concepts thoroughly",
            "Practice basic problems more",
            f"Focus on: {safe_list_to_text(weak_topics, 3, 'all core concepts')}"
        ]
        recommendations = [
            "Retake quiz after studying",
            "Seek additional help or resources",
            "Don't proceed until concepts are clear"
        ]
        insights = "Focus on understanding the basic concepts before moving forward."
        learning_path = [
            "Review chapter material thoroughly",
            "Complete basic practice problems",
            "Retake quiz when ready"
        ]
        next_steps = [
            "Study chapter content",
            "Practice problems",
            "Retake quiz"
        ]

    return {
        'strengths': strengths,
        'improvements': improvements,
        'recommendations': recommendations,
        'insights': insights,
        'learning_path': learning_path,
        'next_steps': next_steps,
        'resources': [
            {
                'title': 'Chapter Review',
                'description': 'Comprehensive chapter material review',
                'type': 'study',
                'url': '#'
            },
            {
                'title': 'Practice Problems',
                'description': 'Additional problems to reinforce learning',
                'type': 'practice', 
                'url': '#'
            }
        ]
    }

def create_quiz_results_dashboard(quiz_results, evaluation, feedback, questions_metadata, passed, chapter_key):
    """Create comprehensive quiz results display with AI insights"""
    score = evaluation.get('score', 0)
    total = evaluation.get('total', 0)
    percentage = evaluation.get('percentage', 0)
    time_taken = quiz_results.get('time_taken', 0)

    return html.Div([
        create_quiz_results_header(score, total, percentage, time_taken, passed, chapter_key),
        create_performance_dashboard(evaluation, feedback, questions_metadata, quiz_results),
        create_ai_insights_section(feedback, evaluation, passed),
        create_question_review_section(questions_metadata, quiz_results),
        create_enhanced_next_steps_section(quiz_results, feedback, passed, chapter_key),
        create_detailed_feedback_modal(quiz_results, evaluation, feedback, passed, chapter_key)
    ], className="container-fluid", style={'backgroundColor': '#f8fafc', 'minHeight': '100vh'})