"""
Courses Component - Updated with proper database integration and collapsible sidebar
Course catalog with chapter-based progression and lock/unlock logic
"""

import dash
from dash import dcc, html, callback, Input, Output, State
import dash_bootstrap_components as dbc
from database.database import DatabaseManager
import json
import sqlite3
from components.sidebar import create_sidebar





def create_courses_page(user_data):
    """Create courses page with enhanced modern styling - LOGIC UNCHANGED"""
    if not user_data:
        return html.Div("Please log in to view courses", className="container-fluid")
    
    db = DatabaseManager()
    user_id = user_data['user_id']
    
    try:
        # Fetch courses from database (same logic)
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_id, title, description, course_data FROM courses")
            courses = cursor.fetchall()
        
        # Fetch user progress and notifications (same logic)
        progress = db.get_user_progress(user_id)
        notifications = db.get_notifications(user_id, limit=10)
        
        # Create sidebar (same logic)
        sidebar = create_sidebar(current_path='/courses', user_data=user_data, notifications=notifications)
        
        # Create course cards (same logic)
        course_cards = []
        for course in courses:
            course_id, title, description, course_data_str = course
            try:
                course_data = json.loads(course_data_str) if course_data_str else {}
                course_cards.append(create_course_card(course_id, {
                    'title': title,
                    'description': description,
                    'chapters': course_data.get('chapters', []),
                    'icon': course_data.get('icon', 'fas fa-book'),
                    'color': course_data.get('color', '#3b82f6'),
                    'difficulty': course_data.get('difficulty', 'Beginner to Advanced'),
                    'duration': course_data.get('duration', '8 weeks')
                }, progress.get(course_id, {})))
            except json.JSONDecodeError:
                continue
        
        content = html.Div([
            # Reference external stylesheet
            html.Link(rel='stylesheet', href='/assets/enhanced-courses.css'),
            
            # Enhanced header section
            html.Div([
                html.H1("Your Learning Journey", className="courses-title"),
                html.P("Discover, learn, and master new skills with our comprehensive courses", 
                      className="courses-subtitle")
            ], className="courses-header"),
            
            # Enhanced search and filter section
            html.Div([
                html.Div([
                    dbc.Input(
                        id="course-search",
                        placeholder="🔍 Search courses...",
                        type="text",
                        className="enhanced-search-input me-3",
                        style={'flex': '1', 'maxWidth': '400px'}
                    ),
                    dbc.Select(
                        id="difficulty-filter",
                        options=[
                            {"label": "All Levels", "value": "all"},
                            {"label": "Beginner", "value": "beginner"},
                            {"label": "Intermediate", "value": "intermediate"},
                            {"label": "Advanced", "value": "advanced"}
                        ],
                        value="all",
                        className="enhanced-filter-select",
                        style={'width': '200px'}
                    )
                ], className="d-flex align-items-center gap-3")
            ], className="enhanced-search-container"),
            
            # Enhanced course grid
            html.Div(id="courses-grid", children=course_cards, className="courses-grid"),
            
            # Enhanced progress summary
            create_progress_summary(user_data, progress, db.get_quiz_history(user_id))
        ], id='courses-content-container', className="enhanced-courses-container", style={
            'paddingLeft': '300px',
            'paddingRight': '30px',
            'paddingTop': '30px',
            'paddingBottom': '30px',
            'transition': 'padding-left 0.3s ease-in-out'
        })
        
        return html.Div([sidebar, content])
        
    except Exception as e:
        return html.Div([
            html.H3("Error Loading Courses", style={'color': '#ef4444'}),
            html.P(f"Unable to load courses: {str(e)}", style={'color': '#6b7280'})
        ], className="container-fluid")

@callback(
    Output('courses-content-container', 'style'),
    Input('sidebar-state', 'data'),
    prevent_initial_call=True
)

def update_courses_padding(sidebar_state):
    """Update courses content padding based on sidebar state"""
    is_collapsed = sidebar_state.get('is_collapsed', False)
    return {
        'paddingLeft': '80px' if is_collapsed else '300px',
        'paddingRight': '30px',
        'paddingTop': '30px',
        'paddingBottom': '30px',
        'background': '#f5f7fa',
        'minHeight': '100vh',
        'transition': 'padding-left 0.3s ease-in-out',
        'fontFamily': 'Inter, sans-serif'
    }

def create_no_courses_message():
    """Create message when no courses are available"""
    return html.Div([
        html.Div([
            html.I(className="fas fa-graduation-cap", style={'fontSize': '4rem', 'color': '#9ca3af', 'marginBottom': '1rem'}),
            html.H3("No Courses Available", style={'color': '#1f2937', 'fontWeight': '600'}),
            html.P("Courses will be available soon. Check back later!", style={'color': '#6b7280'})
        ], style={'textAlign': 'center', 'padding': '4rem'})
    ], className="container-fluid")

def create_course_card(course_id, course_data, user_progress):
    """Create enhanced individual course card with modern styling - LOGIC UNCHANGED"""
    chapters = course_data.get('chapters', [])
    if not chapters:
        return html.Div()
    
    chapter_cards = []
    for chapter in chapters:
        chapter_id = chapter['id']
        is_completed = user_progress.get(chapter_id, {}).get('is_completed', False)
        is_unlocked = user_progress.get(chapter_id, {}).get('is_unlocked', False)
        
        # Unlock the first chapter by default (same logic)
        if chapter_id == chapters[0]['id']:
            is_unlocked = True
        
        # Determine status classes and colors
        if is_completed:
            status_class = "completed"
            status_color = "#22c55e"
            status_icon = "fas fa-check-circle"
            status_text = "Completed"
        elif is_unlocked:
            status_class = "unlocked"
            status_color = "#3b82f6"
            status_icon = "fas fa-play-circle"
            status_text = "Start Chapter"
        else:
            status_class = "locked"
            status_color = "#9ca3af"
            status_icon = "fas fa-lock"
            status_text = "Locked"
        
        chapter_content = html.Div([
            html.Div([
                html.H5(chapter['title'], className="chapter-title"),
                html.P(chapter['description'], className="chapter-description"),
                html.Div([
                    html.Span(topic, className="topic-tag")
                    for topic in chapter.get('topics', ['General Content'])
                ], className="chapter-topics")
            ], className="chapter-info"),
            
            html.Div([
                html.Div([
                    html.I(className=status_icon)
                ], className=f"status-icon {status_class}"),
                html.Div(status_text, className=f"status-text {status_class}")
            ], className="chapter-status")
        ], className="chapter-content")
        
        chapter_card_classes = f"enhanced-chapter-card {status_class}"
        
        if not is_unlocked:
            chapter_cards.append(html.Div([
                chapter_content
            ], className=chapter_card_classes, style={'--chapter-status-color': status_color}))
        else:
            chapter_cards.append(
                html.Div([
                    dcc.Link([chapter_content], 
                            href=f"/chapter/{course_id}_{chapter_id}", 
                            style={'textDecoration': 'none', 'color': 'inherit'})
                ], className=chapter_card_classes, style={'--chapter-status-color': status_color})
            )
    
    # Calculate course progress
    total_chapters = len(chapters)
    completed_chapters = sum(1 for ch in chapters if user_progress.get(ch['id'], {}).get('is_completed', False))
    progress_percentage = (completed_chapters / total_chapters * 100) if total_chapters > 0 else 0
    
    return html.Div([
        html.Div([
            # Enhanced course header
            html.Div([
                html.Div([
                    html.I(className=course_data.get('icon', 'fas fa-book'))
                ], className="course-icon"),
                
                html.H3(course_data['title'], className="course-title"),
                html.P(course_data['description'], className="course-description"),
                
                # Course metadata
                html.Div([
                    html.Span(course_data.get('difficulty', 'Beginner to Advanced'), className="meta-item"),
                    html.Span(course_data.get('duration', '8 weeks'), className="meta-item"),
                    html.Span(f"{completed_chapters}/{total_chapters} chapters", className="meta-item")
                ], className="course-meta"),
                
                # Progress bar
                html.Div([
                    html.Div([
                        html.Div(style={
                            'width': f'{progress_percentage}%',
                            'height': '100%',
                            'background': 'linear-gradient(90deg, #22c55e 0%, #16a34a 100%)',
                            'borderRadius': '4px',
                            'transition': 'width 0.3s ease'
                        })
                    ], style={
                        'width': '100%',
                        'height': '8px',
                        'background': '#f1f5f9',
                        'borderRadius': '4px',
                        'overflow': 'hidden'
                    }),
                    html.Small(f"{progress_percentage:.0f}% complete", 
                              style={'color': '#6b7280', 'fontSize': '0.8rem', 'marginTop': '0.5rem'})
                ], style={'marginBottom': '1rem'})
            ], className="course-header"),
            
            # Enhanced chapters container
            html.Div(chapter_cards, className="chapters-container")
        ])
    ], className="enhanced-course-card", style={'--course-color': course_data.get('color', '#3b82f6')})


def create_progress_summary(user_data, progress, quiz_history):
    """Create enhanced progress summary with modern styling - LOGIC UNCHANGED"""
    if not user_data:
        return html.Div()
    
    # Same calculation logic
    total_chapters = sum(len(course_progress) for course_progress in progress.values())
    chapters_completed = sum(1 for course_progress in progress.values() 
                           for chapter_progress in course_progress.values() 
                           if chapter_progress.get('is_completed', False))
    
    quizzes_taken = len(quiz_history)
    quizzes_passed = len([q for q in quiz_history if q.get('percentage', 0) >= 70])
    avg_score = sum(q.get('percentage', 0) for q in quiz_history) / quizzes_taken if quizzes_taken > 0 else 0
    
    courses_enrolled = len([course_id for course_id, course_progress in progress.items() 
                          if any(ch.get('is_unlocked', False) for ch in course_progress.values())])
    
    return html.Div([
        # Enhanced header
        html.Div([
            html.H3("Your Learning Progress", className="progress-title")
        ], className="progress-header"),
        
        # Enhanced statistics grid
        html.Div([
            html.Div([
                html.H4(str(courses_enrolled), className="stat-number courses"),
                html.P("Courses Enrolled", className="stat-label")
            ], className="stat-card courses"),
            
            html.Div([
                html.H4(str(chapters_completed), className="stat-number chapters"),
                html.P("Chapters Completed", className="stat-label")
            ], className="stat-card chapters"),
            
            html.Div([
                html.H4(str(quizzes_passed), className="stat-number quizzes"),
                html.P("Quizzes Passed", className="stat-label")
            ], className="stat-card quizzes"),
            
            html.Div([
                html.H4(f"{avg_score:.0f}%" if avg_score > 0 else "0%", className="stat-number score"),
                html.P("Average Score", className="stat-label")
            ], className="stat-card score")
        ], className="progress-stats")
    ], className="enhanced-progress-summary")


@callback(
    Output("courses-grid", "children"),
    [Input("course-search", "value"),
     Input("difficulty-filter", "value"),
     Input('user-session', 'data')],
    prevent_initial_call=True
)
def filter_courses(search_value, difficulty_filter, user_data):
    """Filter courses based on search and user progress"""
    if not user_data:
        return []
    
    db = DatabaseManager()
    user_id = user_data['user_id']
    
    try:
        progress = db.get_user_progress(user_id)
        
        with sqlite3.connect(db.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_id, title, description, course_data FROM courses")
            courses = cursor.fetchall()
        
        filtered_courses = []
        for course in courses:
            course_id, title, description, course_data_str = course
            try:
                course_data = json.loads(course_data_str) if course_data_str else {}
            except json.JSONDecodeError:
                continue
            
            if search_value and search_value.lower() not in title.lower() and search_value.lower() not in description.lower():
                continue
                if difficulty_filter != "all" and course_data.get('difficulty', '').lower() != difficulty_filter.lower():
                    continue
                
            filtered_courses.append(create_course_card(course_id, {
                'title': title,
                'description': description,
                'chapters': course_data.get('chapters', []),
                'icon': course_data.get('icon', 'fas fa-book'),
                'color': course_data.get('color', '#3b82f6'),
                'difficulty': course_data.get('difficulty', 'Beginner to Advanced'),
                'duration': course_data.get('duration', '8 weeks')
            }, progress.get(course_id, {})))
        
        return filtered_courses
        
    except Exception as e:
        return [html.Div(f"Error filtering courses: {str(e)}", style={'color': '#ef4444'})]