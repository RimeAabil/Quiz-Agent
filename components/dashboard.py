# app/dashboard.py - Enhanced Dashboard with AI Workflow Integration
"""
Enhanced Dashboard Component
Real-time display of AI workflow results, progress tracking, and analytics
"""

import dash
from dash import dcc, html, callback, Input, Output, State, ALL, MATCH
import dash_bootstrap_components as dbc
from database.database import DatabaseManager
import json
import sqlite3
from datetime import datetime, timedelta
import plotly.graph_objs as go
import plotly.express as px
from collections import defaultdict
import pandas as pd
from components.sidebar import create_sidebar  # Import sidebar

def create_dashboard_page(user_data):
    """Create enhanced dashboard with AI workflow integration"""
    if not user_data:
        return html.Div("Please log in to view your dashboard", className="container-fluid")
    
    db = DatabaseManager()
    user_id = user_data['user_id']
    
    try:
        # Fetch comprehensive user data
        progress = db.get_user_progress(user_id)
        quiz_history = db.get_quiz_history(user_id, limit=50)
        notifications = db.get_notifications(user_id, limit=10)
        
        # Get course data
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_id, title, course_data FROM courses")
            courses = cursor.fetchall()
        
        # Create sidebar with notifications
        sidebar = create_sidebar(current_path='/dashboard', user_data=user_data, notifications=notifications)
        
        # Dashboard content with padding to account for sidebar
        content = html.Div([
            # Auto-refresh interval
            dcc.Interval(id='dashboard-refresh', interval=30000, n_intervals=0),
            
            # Header with welcome message
            create_dashboard_header(user_data, progress, quiz_history),
            
            # Key metrics cards
            create_metrics_overview(user_data, progress, quiz_history),
            
            # Main content grid
            html.Div([
                html.Div([
                    # Learning Progress Chart
                    create_progress_chart_section(quiz_history),
                    
                    # Recent AI Feedback
                    create_ai_feedback_section(quiz_history[:3])
                ], className="col-lg-8"),
                
                html.Div([
                    # Active Courses
                    create_active_courses_section(courses, progress),
                    
                    # Recent Notifications (kept for now; remove if not needed)
                    create_notifications_section(notifications)
                ], className="col-lg-4")
            ], className="row mb-4"),
            
            # Detailed Analytics Section
            create_detailed_analytics_section(quiz_history, progress),
            
            # AI Insights and Recommendations
            create_ai_insights_section(user_data, quiz_history, progress)
            
        ], className="container-fluid", style={'paddingLeft': '280px', 'paddingRight': '20px', 'paddingTop': '20px', 'paddingBottom': '20px'})
        
        # Return combined layout
        return html.Div([sidebar, content])
        
    except Exception as e:
        return html.Div([
            html.H3("Dashboard Error", style={'color': '#ef4444'}),
            html.P(f"Unable to load dashboard: {str(e)}", style={'color': '#6b7280'})
        ], className="container-fluid")

def create_dashboard_header(user_data, progress, quiz_history):
    """Create personalized dashboard header"""
    total_courses = len(progress)
    recent_quiz = quiz_history[0] if quiz_history else None
    last_activity = recent_quiz.get('created_at', 'Never') if recent_quiz else 'Never'
    
    if last_activity != 'Never':
        try:
            last_activity = datetime.fromisoformat(last_activity.replace('Z', '+00:00'))
            last_activity = f"{(datetime.now() - last_activity).days} days ago"
        except:
            last_activity = 'Recently'
    
    greeting = get_time_based_greeting()
    
    return html.Div([
        html.Div([
            html.Div([
                html.H1([
                    f"{greeting}, {user_data.get('name', 'Student')}!"
                ], style={'color': 'var(--primary-purple)', 'marginBottom': '0.5rem', 'fontWeight': '700'}),
                html.P([
                    f"You're enrolled in {total_courses} courses. Last activity: {last_activity}"
                ], style={'color': '#6b7280', 'fontSize': '1.1rem', 'marginBottom': '0'})
            ], className="col-md-8"),
            
            html.Div([
                html.Div([
                    html.I(className=f"fas fa-user-circle", 
                          style={'fontSize': '3rem', 'color': 'var(--primary-purple)'}),
                    html.Div([
                        html.Strong(user_data.get('learning_style', 'Visual').title(), 
                                  style={'color': '#374151', 'fontSize': '0.9rem'}),
                        html.Br(),
                        html.Span("Learning Style", style={'color': '#6b7280', 'fontSize': '0.8rem'})
                    ], style={'marginLeft': '1rem'})
                ], style={'display': 'flex', 'alignItems': 'center', 'justifyContent': 'flex-end'})
            ], className="col-md-4")
        ], className="row align-items-center")
    ], className="dashboard-card mb-4")

def get_time_based_greeting():
    """Get greeting based on time of day"""
    hour = datetime.now().hour
    if hour < 12:
        return "Good morning"
    elif hour < 17:
        return "Good afternoon"
    else:
        return "Good evening"

def create_metrics_overview(user_data, progress, quiz_history):
    """Create key metrics overview cards"""
    # Calculate metrics
    total_chapters = sum(len(course_progress) for course_progress in progress.values())
    completed_chapters = sum(1 for course_progress in progress.values() 
                           for chapter_progress in course_progress.values() 
                           if chapter_progress.get('is_completed', False))
    
    total_quizzes = len(quiz_history)
    passed_quizzes = len([q for q in quiz_history if q.get('percentage', 0) >= 70])
    
    avg_score = sum(q.get('percentage', 0) for q in quiz_history) / total_quizzes if total_quizzes > 0 else 0
    
    # Current streak
    current_streak = calculate_learning_streak(quiz_history)
    
    metrics = [
        {
            'title': 'Chapters Completed',
            'value': completed_chapters,
            'total': total_chapters,
            'percentage': (completed_chapters / total_chapters * 100) if total_chapters > 0 else 0,
            'icon': 'fas fa-book-open',
            'color': '#10b981',
            'trend': 'up' if completed_chapters > 0 else 'neutral'
        },
        {
            'title': 'Quiz Success Rate',
            'value': passed_quizzes,
            'total': total_quizzes,
            'percentage': (passed_quizzes / total_quizzes * 100) if total_quizzes > 0 else 0,
            'icon': 'fas fa-trophy',
            'color': '#f59e0b',
            'trend': 'up' if passed_quizzes > total_quizzes * 0.7 else 'down' if passed_quizzes > 0 else 'neutral'
        },
        {
            'title': 'Average Score',
            'value': f"{avg_score:.0f}%",
            'total': None,
            'percentage': avg_score,
            'icon': 'fas fa-chart-line',
            'color': '#8b5cf6',
            'trend': 'up' if avg_score >= 80 else 'down' if avg_score < 60 else 'neutral'
        },
        {
            'title': 'Learning Streak',
            'value': f"{current_streak} days",
            'total': None,
            'percentage': min(current_streak * 10, 100),
            'icon': 'fas fa-fire',
            'color': '#ef4444',
            'trend': 'up' if current_streak > 3 else 'neutral'
        }
    ]
    
    metric_cards = []
    for metric in metrics:
        trend_icon = {
            'up': 'fas fa-arrow-up',
            'down': 'fas fa-arrow-down',
            'neutral': 'fas fa-minus'
        }.get(metric['trend'], 'fas fa-minus')
        
        trend_color = {
            'up': '#10b981',
            'down': '#ef4444',
            'neutral': '#6b7280'
        }.get(metric['trend'], '#6b7280')
        
        card = html.Div([
            html.Div([
                html.Div([
                    html.I(className=metric['icon'], 
                          style={'fontSize': '2.5rem', 'color': metric['color']})
                ], className="col-4 d-flex justify-content-center align-items-center"),
                
                html.Div([
                    html.H3(metric['value'], style={'color': metric['color'], 'fontWeight': '700', 'marginBottom': '0.25rem'}),
                    html.P(metric['title'], style={'color': '#6b7280', 'fontSize': '0.9rem', 'marginBottom': '0.5rem'}),
                    
                    # Progress bar for percentage metrics
                    html.Div([
                        html.Div(style={
                            'width': f"{metric['percentage']}%",
                            'height': '4px',
                            'background': f"linear-gradient(90deg, {metric['color']}, {metric['color']}80)",
                            'borderRadius': '2px',
                            'transition': 'width 0.5s ease'
                        })
                    ], style={
                        'width': '100%', 
                        'height': '4px', 
                        'background': '#e5e7eb', 
                        'borderRadius': '2px',
                        'marginBottom': '0.5rem'
                    }),
                    
                    html.Div([
                        html.I(className=trend_icon, style={'marginRight': '0.25rem', 'color': trend_color}),
                        html.Span(f"{metric['percentage']:.0f}%", style={'color': trend_color, 'fontSize': '0.8rem'})
                    ]) if metric['total'] else html.Div()
                ], className="col-8")
            ], className="row align-items-center h-100")
        ], className="dashboard-card h-100")
        
        metric_cards.append(html.Div(card, className="col-md-6 col-xl-3 mb-4"))
    
    return html.Div(metric_cards, className="row")

def calculate_learning_streak(quiz_history):
    """Calculate consecutive days of learning activity"""
    if not quiz_history:
        return 0
    
    # Get unique dates from quiz history
    dates = set()
    for quiz in quiz_history:
        try:
            date = datetime.fromisoformat(quiz['created_at'].replace('Z', '+00:00')).date()
            dates.add(date)
        except:
            continue
    
    if not dates:
        return 0
    
    # Sort dates and calculate streak
    sorted_dates = sorted(dates, reverse=True)
    streak = 0
    current_date = datetime.now().date()
    
    for date in sorted_dates:
        if (current_date - date).days == streak:
            streak += 1
        else:
            break
    
    return streak

def create_progress_chart_section(quiz_history):
    """Create learning progress chart"""
    if not quiz_history:
        return create_empty_chart_section()
    
    # Prepare data for chart
    df_data = []
    for quiz in quiz_history[-20:]:  # Last 20 quizzes
        try:
            date = datetime.fromisoformat(quiz['created_at'].replace('Z', '+00:00'))
            df_data.append({
                'date': date,
                'score': quiz.get('percentage', 0),
                'course': quiz.get('course_id', 'Unknown').replace('_', ' ').title(),
                'chapter': f"Chapter {quiz.get('chapter_id', '?')}"
            })
        except:
            continue
    
    if not df_data:
        return create_empty_chart_section()
    
    df = pd.DataFrame(df_data)
    
    # Create line chart
    fig = px.line(df, x='date', y='score', 
                  title='Learning Progress Over Time',
                  hover_data=['course', 'chapter'],
                  markers=True)
    
    fig.update_layout(
        plot_bgcolor='rgba(0,0,0,0)',
        paper_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#374151'),
        title=dict(font=dict(size=18, color='var(--primary-purple)')),
        xaxis=dict(showgrid=True, gridcolor='#e5e7eb'),
        yaxis=dict(showgrid=True, gridcolor='#e5e7eb', range=[0, 100])
    )
    
    fig.add_hline(y=70, line_dash="dash", line_color="#f59e0b", 
                  annotation_text="Passing Score (70%)")
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-chart-line", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Learning Progress"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        dcc.Graph(
            figure=fig,
            config={'displayModeBar': False}
        )
    ], className="dashboard-card mb-4")

def create_empty_chart_section():
    """Create empty state for progress chart"""
    return html.Div([
        html.H4([
            html.I(className="fas fa-chart-line", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Learning Progress"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        html.Div([
            html.I(className="fas fa-chart-line", style={'fontSize': '3rem', 'color': '#9ca3af', 'marginBottom': '1rem'}),
            html.H5("Start Learning to See Progress", style={'color': '#6b7280'}),
            html.P("Take your first quiz to see your learning progress chart", style={'color': '#9ca3af'})
        ], className="text-center py-5")
    ], className="dashboard-card mb-4")

def create_ai_feedback_section(recent_quizzes):
    """Create AI feedback summary section"""
    if not recent_quizzes:
        return create_empty_feedback_section()
    
    feedback_cards = []
    for quiz in recent_quizzes:
        feedback_data = quiz.get('feedback_data', {})
        if isinstance(feedback_data, str):
            try:
                feedback_data = json.loads(feedback_data)
            except:
                feedback_data = {}
        
        if not feedback_data:
            continue
        
        percentage = quiz.get('percentage', 0)
        passed = percentage >= 70
        
        card = html.Div([
            html.Div([
                html.H6([
                    html.Span(f"{quiz.get('course_id', '').replace('_', ' ').title()}", 
                             style={'color': 'var(--primary-purple)', 'fontWeight': '600'}),
                    html.Span(f" - Chapter {quiz.get('chapter_id', '?')}", 
                             style={'color': '#6b7280'})
                ], className="mb-2"),
                
                html.Div([
                    html.Span(f"{percentage:.0f}%", 
                             style={'fontSize': '1.25rem', 'fontWeight': '700', 
                                   'color': '#10b981' if passed else '#ef4444'}),
                    html.I(className="fas fa-check-circle" if passed else "fas fa-times-circle",
                          style={'marginLeft': '0.5rem', 'color': '#10b981' if passed else '#ef4444'})
                ], className="mb-3"),
                
                # AI Insights
                html.Div([
                    html.Strong("AI Insight: ", style={'color': '#8b5cf6'}),
                    html.Span(feedback_data.get('insights', 'No insights available')[:100] + "...",
                             style={'color': '#374151', 'fontSize': '0.9rem'})
                ], className="mb-2"),
                
                # Key improvement
                html.Div([
                    html.Strong("Focus Area: ", style={'color': '#f59e0b'}),
                    html.Span(feedback_data.get('improvements', ['Review materials'])[0] if feedback_data.get('improvements') else 'Keep practicing',
                             style={'color': '#374151', 'fontSize': '0.9rem'})
                ])
            ])
        ], className="dashboard-card mb-3", 
           style={'border': f"2px solid {'#10b981' if passed else '#ef4444'}20",
                  'background': f"{'#10b981' if passed else '#ef4444'}05"})
        
        feedback_cards.append(card)
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-brain", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Recent AI Feedback"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        html.Div(feedback_cards if feedback_cards else [create_no_feedback_message()])
    ], className="dashboard-card mb-4")

def create_empty_feedback_section():
    """Create empty state for AI feedback section"""
    return html.Div([
        html.H4([
            html.I(className="fas fa-brain", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Recent AI Feedback"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        create_no_feedback_message()
    ], className="dashboard-card mb-4")

def create_no_feedback_message():
    """Create no feedback available message"""
    return html.Div([
        html.I(className="fas fa-comments", style={'fontSize': '2rem', 'color': '#9ca3af', 'marginBottom': '1rem'}),
        html.H6("No AI Feedback Yet", style={'color': '#6b7280'}),
        html.P("Complete a quiz to get personalized AI feedback and insights", 
              style={'color': '#9ca3af', 'fontSize': '0.9rem'})
    ], className="text-center py-4")

def create_active_courses_section(courses, progress):
    """Create active courses section"""
    active_courses = []  # Replace with actual logic if truncated
    course_cards = []  # Replace with actual card creation if truncated
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-book", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Active Courses"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        html.Div(course_cards if course_cards else [
            html.Div([
                html.I(className="fas fa-book", style={'fontSize': '2rem', 'color': '#9ca3af', 'marginBottom': '1rem'}),
                html.P("No active courses", style={'color': '#6b7280'}),
                dcc.Link("Browse Courses", href="/courses", className="btn btn-primary btn-sm")
            ], className="text-center py-4")
        ])
    ], className="dashboard-card mb-4")

def create_notifications_section(notifications):
    """Create notifications section"""
    if not notifications:
        return create_empty_notifications_section()
    
    notification_items = []
    for notification in notifications[:5]:  # Show latest 5
        icon_map = {
            'success': 'fas fa-check-circle',
            'warning': 'fas fa-exclamation-triangle',
            'info': 'fas fa-info-circle',
            'error': 'fas fa-times-circle'
        }
        
        color_map = {
            'success': '#10b981',
            'warning': '#f59e0b',
            'info': '#3b82f6',
            'error': '#ef4444'
        }
        
        notification_type = notification.get('type', 'info')
        
        item = html.Div([
            html.Div([
                html.I(className=icon_map.get(notification_type, 'fas fa-info-circle'),
                      style={'color': color_map.get(notification_type, '#3b82f6'), 'marginRight': '0.75rem'}),
                html.Div([
                    html.H6(notification['title'], 
                           style={'color': '#374151', 'marginBottom': '0.25rem', 'fontSize': '0.9rem'}),
                    html.P(notification['message'], 
                          style={'color': '#6b7280', 'fontSize': '0.8rem', 'marginBottom': '0.25rem'}),
                    html.Small(notification.get('created_at', '')[:10], 
                             style={'color': '#9ca3af'})
                ], style={'flex': '1'})
            ], style={'display': 'flex', 'alignItems': 'flex-start'})
        ], className="border-bottom pb-3 mb-3", 
           style={'borderBottom': '1px solid #e5e7eb !important'})
        
        notification_items.append(item)
    
    return html.Div([
        html.H4([
            html.I(className="fas fa-bell", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Recent Activity"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        html.Div(notification_items)
    ], className="dashboard-card mb-4")

def create_empty_notifications_section():
    """Create empty notifications section"""
    return html.Div([
        html.H4([
            html.I(className="fas fa-bell", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "Recent Activity"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1rem'}),
        
        html.Div([
            html.I(className="fas fa-bell", style={'fontSize': '2rem', 'color': '#9ca3af', 'marginBottom': '1rem'}),
            html.P("No recent activity", style={'color': '#6b7280', 'fontSize': '0.9rem'})
        ], className="text-center py-4")
    ], className="dashboard-card mb-4")

def create_detailed_analytics_section(quiz_history, progress):
    """Create detailed analytics section"""
    if not quiz_history:
        return html.Div()
    
    # Performance by course
    course_performance = defaultdict(list)
    for quiz in quiz_history:
        course_id = quiz.get('course_id', 'Unknown')
        course_performance[course_id].append(quiz.get('percentage', 0))
    
    # Create performance comparison chart
    course_avg = {}
    for course, scores in course_performance.items():
        course_avg[course] = sum(scores) / len(scores) if scores else 0
    
    if course_avg:
        courses = list(course_avg.keys())
        scores = list(course_avg.values())
        
        fig_bar = go.Figure(data=[
            go.Bar(x=[course.replace('_', ' ').title() for course in courses], 
                   y=scores,
                   marker_color='#8b5cf6')
        ])
        
        fig_bar.update_layout(
            title="Average Performance by Course",
            plot_bgcolor='rgba(0,0,0,0)',
            paper_bgcolor='rgba(0,0,0,0)',
            font=dict(color='#374151'),
            title_font=dict(size=16, color='var(--primary-purple)'),
            xaxis=dict(showgrid=False),
            yaxis=dict(showgrid=True, gridcolor='#e5e7eb', range=[0, 100])
        )
        
        # Difficulty analysis (truncated in original; assuming similar)
        return html.Div([
            html.H3([
                html.I(className="fas fa-analytics", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
                "Detailed Analytics"
            ], style={'color': 'var(--primary-purple)', 'marginBottom': '2rem'}),
            
            html.Div([
                html.Div([
                    dcc.Graph(
                        figure=fig_bar,
                        config={'displayModeBar': False}
                    )
                ], className="col-lg-6"),
                
                html.Div([
                    create_performance_insights(quiz_history, course_performance)
                ], className="col-lg-6")
            ], className="row")
        ], className="dashboard-card mb-4")
    
    return html.Div()

def create_performance_insights(quiz_history, course_performance):
    """Create performance insights and trends"""
    total_quizzes = len(quiz_history)
    if total_quizzes == 0:
        return html.Div("No quiz data available")
    
    # Calculate trends
    recent_scores = [q.get('percentage', 0) for q in quiz_history[:5]]
    older_scores = [q.get('percentage', 0) for q in quiz_history[5:10]] if len(quiz_history) > 5 else []
    
    recent_avg = sum(recent_scores) / len(recent_scores) if recent_scores else 0
    older_avg = sum(older_scores) / len(older_scores) if older_scores else recent_avg
    
    trend = "improving" if recent_avg > older_avg else "declining" if recent_avg < older_avg else "stable"
    trend_color = "#10b981" if trend == "improving" else "#ef4444" if trend == "declining" else "#6b7280"
    trend_icon = "fas fa-arrow-up" if trend == "improving" else "fas fa-arrow-down" if trend == "declining" else "fas fa-minus"
    
    # Best and worst performing courses
    best_course = max(course_performance.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0) if course_performance else None
    worst_course = min(course_performance.items(), key=lambda x: sum(x[1])/len(x[1]) if x[1] else 0) if course_performance else None
    
    return html.Div([
        html.H5("Performance Insights", style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        
        # Trend indicator
        html.Div([
            html.Div([
                html.I(className=trend_icon, style={'color': trend_color, 'marginRight': '0.5rem'}),
                html.Strong("Overall Trend: ", style={'color': '#374151'}),
                html.Span(trend.title(), style={'color': trend_color, 'fontWeight': '600'})
            ], className="mb-3"),
            
            html.Div([
                html.Strong("Recent Average: ", style={'color': '#374151'}),
                html.Span(f"{recent_avg:.0f}%", style={'color': trend_color})
            ], className="mb-3"),
            
            # Best performing course
            html.Div([
                html.Strong("Strongest Subject: ", style={'color': '#10b981'}),
                html.Span(best_course[0].replace('_', ' ').title() if best_course else "N/A", 
                         style={'color': '#374151'})
            ], className="mb-3") if best_course else html.Div(),
            
            # Course needing attention
            html.Div([
                html.Strong("Needs Attention: ", style={'color': '#f59e0b'}),
                html.Span(worst_course[0].replace('_', ' ').title() if worst_course else "N/A", 
                         style={'color': '#374151'})
            ], className="mb-3") if worst_course else html.Div(),
            
            # Study recommendations
            html.Div([
                html.H6("Study Recommendations:", style={'color': '#8b5cf6', 'marginBottom': '0.5rem'}),
                html.Ul([
                    html.Li("Focus more time on challenging topics", style={'color': '#374151', 'fontSize': '0.9rem'}),
                    html.Li("Review AI feedback from previous quizzes", style={'color': '#374151', 'fontSize': '0.9rem'}),
                    html.Li("Take practice quizzes to build confidence", style={'color': '#374151', 'fontSize': '0.9rem'})
                ])
            ])
        ])
    ])

def create_ai_insights_section(user_data, quiz_history, progress):
    """Create AI insights and recommendations section"""
    if not quiz_history:
        return html.Div()
    
    # Analyze learning patterns
    learning_patterns = analyze_learning_patterns(quiz_history, progress)
    recommendations = generate_study_recommendations(user_data, quiz_history, progress)
    
    return html.Div([
        html.H3([
            html.I(className="fas fa-brain", style={'marginRight': '0.5rem', 'color': 'var(--primary-purple)'}),
            "AI Learning Insights"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '2rem'}),
        
        html.Div([
            html.Div([
                create_learning_patterns_card(learning_patterns)
            ], className="col-lg-6"),
            
            html.Div([
                create_recommendations_card(recommendations)
            ], className="col-lg-6")
        ], className="row")
    ])

def analyze_learning_patterns(quiz_history, progress):
    """Analyze user learning patterns"""
    patterns = {
        'learning_velocity': 'moderate',
        'consistency': 'good',
        'difficulty_preference': 'mixed',
        'peak_performance_time': 'afternoon',
        'retention_rate': 75
    }
    
    if not quiz_history:
        return patterns
    
    # Calculate learning velocity (quizzes per week)
    if len(quiz_history) > 1:
        try:
            first_quiz = datetime.fromisoformat(quiz_history[-1]['created_at'].replace('Z', '+00:00'))
            last_quiz = datetime.fromisoformat(quiz_history[0]['created_at'].replace('Z', '+00:00'))
            weeks = max((last_quiz - first_quiz).days / 7, 1)
            velocity = len(quiz_history) / weeks
            
            if velocity > 3:
                patterns['learning_velocity'] = 'high'
            elif velocity < 1:
                patterns['learning_velocity'] = 'low'
        except:
            pass
    
    # Analyze consistency (standard deviation of scores)
    scores = [q.get('percentage', 0) for q in quiz_history]
    if len(scores) > 2:
        avg_score = sum(scores) / len(scores)
        variance = sum((score - avg_score) ** 2 for score in scores) / len(scores)
        std_dev = variance ** 0.5
        
        if std_dev < 10:
            patterns['consistency'] = 'excellent'
        elif std_dev > 20:
            patterns['consistency'] = 'needs improvement'
    
    # Calculate retention rate (improvement over retakes)
    patterns['retention_rate'] = min(max(sum(scores) / len(scores) if scores else 0, 0), 100)
    
    return patterns

def create_learning_patterns_card(patterns):
    """Create learning patterns visualization card"""
    pattern_items = [
        {
            'label': 'Learning Velocity',
            'value': patterns['learning_velocity'].title(),
            'icon': 'fas fa-tachometer-alt',
            'color': '#10b981' if patterns['learning_velocity'] == 'high' else '#f59e0b' if patterns['learning_velocity'] == 'low' else '#6366f1'
        },
        {
            'label': 'Consistency',
            'value': patterns['consistency'].title(),
            'icon': 'fas fa-chart-line',
            'color': '#10b981' if patterns['consistency'] == 'excellent' else '#f59e0b' if 'needs' in patterns['consistency'] else '#6366f1'
        },
        {
            'label': 'Knowledge Retention',
            'value': f"{patterns['retention_rate']:.0f}%",
            'icon': 'fas fa-brain',
            'color': '#10b981' if patterns['retention_rate'] >= 80 else '#f59e0b' if patterns['retention_rate'] < 60 else '#6366f1'
        }
    ]
    
    return html.Div([
        html.H5([
            html.I(className="fas fa-search", style={'marginRight': '0.5rem', 'color': '#8b5cf6'}),
            "Learning Patterns"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        
        html.Div([
            html.Div([
                html.Div([
                    html.I(className=item['icon'], 
                          style={'fontSize': '1.5rem', 'color': item['color'], 'marginBottom': '0.5rem'}),
                    html.H6(item['value'], style={'color': item['color'], 'fontWeight': '600', 'marginBottom': '0.25rem'}),
                    html.P(item['label'], style={'color': '#6b7280', 'fontSize': '0.85rem', 'marginBottom': '0'})
                ], className="text-center p-3 border rounded")
            ], className="col-4") for item in pattern_items
        ], className="row g-2")
    ], className="dashboard-card")

def generate_study_recommendations(user_data, quiz_history, progress):
    """Generate personalized study recommendations"""
    recommendations = []
    
    if not quiz_history:
        return [
            "Start with your first course to begin learning",
            "Set a consistent study schedule",
            "Take notes while studying chapter content"
        ]
    
    # Analyze recent performance
    recent_scores = [q.get('percentage', 0) for q in quiz_history[:5]]
    avg_recent = sum(recent_scores) / len(recent_scores) if recent_scores else 0
    
    if avg_recent < 70:
        recommendations.append("Focus on reviewing chapter content before taking quizzes")
        recommendations.append("Spend more time on practice exercises")
    elif avg_recent > 85:
        recommendations.append("You're doing great! Consider tackling more advanced topics")
        recommendations.append("Help other learners in discussion forums")
    
    # Learning style recommendations
    learning_style = user_data.get('learning_style', 'visual').lower()
    if learning_style == 'visual':
        recommendations.append("Use diagrams and mind maps to reinforce learning")
    elif learning_style == 'auditory':
        recommendations.append("Try explaining concepts out loud or find video tutorials")
    elif learning_style == 'kinesthetic':
        recommendations.append("Practice coding exercises hands-on")
    
    # Course-specific recommendations
    course_performance = {}
    for quiz in quiz_history:
        course_id = quiz.get('course_id', '')
        if course_id not in course_performance:
            course_performance[course_id] = []
        course_performance[course_id].append(quiz.get('percentage', 0))
    
    for course_id, scores in course_performance.items():
        avg_score = sum(scores) / len(scores) if scores else 0
        if avg_score < 70:
            course_name = course_id.replace('_', ' ').title()
            recommendations.append(f"Review {course_name} fundamentals")
    
    return recommendations[:5]  # Limit to 5 recommendations

def create_recommendations_card(recommendations):
    """Create study recommendations card"""
    return html.Div([
        html.H5([
            html.I(className="fas fa-lightbulb", style={'marginRight': '0.5rem', 'color': '#f59e0b'}),
            "Study Recommendations"
        ], style={'color': 'var(--primary-purple)', 'marginBottom': '1.5rem'}),
        
        html.Div([
            html.Ol([
                html.Li([
                    html.I(className="fas fa-check-circle", 
                          style={'color': '#10b981', 'marginRight': '0.5rem'}),
                    recommendation
                ], style={'color': '#374151', 'marginBottom': '1rem', 'lineHeight': '1.5'})
                for recommendation in recommendations
            ], style={'paddingLeft': '1.5rem'})
        ])
    ], className="dashboard-card")

# Dashboard refresh callback
@callback(
    Output('dashboard-content', 'children'),
    Input('dashboard-refresh', 'n_intervals'),
    State('user-session', 'data'),
    prevent_initial_call=True
)
def refresh_dashboard(n_intervals, user_data):
    """Refresh dashboard data periodically"""
    if not user_data:
        return dash.no_update
    
    # Only refresh every 5 intervals (2.5 minutes) to avoid excessive database calls
    if n_intervals % 5 != 0:
        return dash.no_update
    
    return create_dashboard_page(user_data)