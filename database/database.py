# app/database.py
import sqlite3
import json
from datetime import datetime
from typing import Dict, List, Any, Optional
import re
import os
import bcrypt
import logging

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

class DatabaseManager:
    """Handles all database operations for the learning platform"""
    
    def __init__(self, db_path: str = "learning_platform.db"):
        self.db_path = db_path
        self.init_database()
    
    def init_database(self):
        """Initialize database with required tables"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Users table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS users (
                    user_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    email TEXT UNIQUE NOT NULL,
                    password TEXT NOT NULL,
                    learning_style TEXT,
                    avatar TEXT,
                    created_at TIMESTAMP,
                    updated_at TIMESTAMP,
                    profile_data TEXT
                )
            ''')
            
            # Courses table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS courses (
                    course_id TEXT PRIMARY KEY,
                    title TEXT NOT NULL,
                    description TEXT,
                    category TEXT,
                    difficulty_level TEXT,
                    total_chapters INTEGER,
                    course_data TEXT,
                    created_at TIMESTAMP
                )
            ''')
            
            # User Progress table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS user_progress (
                    progress_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    course_id TEXT,
                    chapter_id TEXT,
                    is_completed BOOLEAN DEFAULT FALSE,
                    is_unlocked BOOLEAN DEFAULT FALSE,
                    score INTEGER DEFAULT 0,
                    attempts INTEGER DEFAULT 0,
                    completion_date TIMESTAMP,
                    progress_data TEXT,
                    last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (user_id),
                    FOREIGN KEY (course_id) REFERENCES courses (course_id),
                    UNIQUE(user_id, course_id, chapter_id)
                )
            ''')
            
            # Quiz Results table
            cursor.execute('''
            CREATE TABLE IF NOT EXISTS quiz_results (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT NOT NULL,
                course_id TEXT NOT NULL,
                chapter_id TEXT NOT NULL,
                score INTEGER NOT NULL,
                total_questions INTEGER NOT NULL,
                percentage REAL NOT NULL,
                passed BOOLEAN NOT NULL DEFAULT FALSE,
                time_taken INTEGER DEFAULT 0,
                quiz_data TEXT NOT NULL,
                user_answers TEXT NOT NULL,
                evaluation TEXT NOT NULL,
                questions_metadata TEXT DEFAULT '[]',
                timestamp TEXT NOT NULL,
                created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            ''')
            
            # Notifications table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS notifications (
                    notification_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT,
                    title TEXT,
                    message TEXT,
                    type TEXT,
                    is_read BOOLEAN DEFAULT FALSE,
                    created_at TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            ''')
            
            # Achievements table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS achievements (
                achievement_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                achievement_type TEXT,
                title TEXT,
                description TEXT,
                icon TEXT,
                earned_at TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
            ''')
            
            # Quizzes table
            cursor.execute('''
                CREATE TABLE IF NOT EXISTS quizzes (
                quiz_id INTEGER PRIMARY KEY AUTOINCREMENT,
                user_id TEXT,
                course_id TEXT,
                chapter_id TEXT,
                quiz_data TEXT,
                created_at TIMESTAMP,
                FOREIGN KEY (user_id) REFERENCES users (user_id),
                FOREIGN KEY (course_id) REFERENCES courses (course_id)
                )
            ''')
            
            conn.commit()
            self.init_default_courses()
    
    def init_default_courses(self):
        """Initialize default courses with simplified content"""
        courses_data = {
            "python_programming": {
                "title": "Python Programming",
                "description": "Master Python from basics to advanced concepts",
                "category": "Programming",
                "difficulty_level": "Beginner to Advanced",
                "total_chapters": 6,
                "course_data": json.dumps({
                    "icon": "fab fa-python",
                    "color": "#3776ab",
                    "difficulty": "Beginner to Advanced",
                    "duration": "8 weeks",
                    "chapters": [
                        {
                            "id": "1",
                            "title": "Python Basics",
                            "description": "Variables, data types, basic operations",
                            "topics": ["Variables", "Data Types", "Print Function", "Basic Operators"],
                            "content": """# Python Basics
Python is a versatile, high-level programming language known for its readability and simplicity. This chapter introduces the foundational concepts you'll need to start coding in Python.

## Variables
Variables in Python are used to store data. They are created when you assign a value to a name using the `=` operator.
- **Syntax**: `variable_name = value`
- **Example**:
  ```python
  name = "Alice"
  age = 25
  ```
- Variables can hold different types of data, and you don't need to declare the type explicitly.

## Data Types
Python supports various data types, including:
- **Integers**: Whole numbers (e.g., `42`, `-10`)
- **Floats**: Decimal numbers (e.g., `3.14`, `0.001`)
- **Strings**: Text data (e.g., `"Hello, World!"`)
- **Booleans**: `True` or `False`
- **Example**:
  ```python
  number = 42        # Integer
  pi = 3.14          # Float
  greeting = "Hello"  # String
  is_student = True  # Boolean
  ```

## Print Function
The `print()` function outputs data to the console.
- **Syntax**: `print(value)`
- **Example**:
  ```python
  print("Welcome to Python!")
  print(age)  # Outputs: 25
  ```

## Basic Operators
Operators perform operations on variables and values:
- **Arithmetic**: `+`, `-`, `*`, `/`, `//` (integer division), `%` (modulus), `**` (exponentiation)
- **Example**:
  ```python
  a = 10
  b = 3
  print(a + b)   # Outputs: 13
  print(a / b)   # Outputs: 3.333...
  print(a ** 2)  # Outputs: 100
  ```"""
                        },
                        {
                            "id": "2",
                            "title": "Control Flow",
                            "description": "If statements, loops, conditionals",
                            "topics": ["If-Elif-Else", "For Loops", "While Loops", "Break/Continue"],
                            "content": """# Control Flow
Control flow statements allow you to control the execution of your code based on conditions or repetition.

## If-Elif-Else
The `if`, `elif`, and `else` statements execute code blocks based on conditions.
- **Syntax**:
  ```python
  if condition:
      # Code block
  elif another_condition:
      # Code block
  else:
      # Code block
  ```
- **Example**:
  ```python
  score = 85
  if score >= 90:
      print("A")
  elif score >= 80:
      print("B")
  else:
      print("C or below")
  # Outputs: B
  ```

## For Loops
For loops iterate over a sequence (like a list or range).
- **Syntax**: `for variable in sequence:`
- **Example**:
  ```python
  for i in range(5):
      print(i)  # Outputs: 0, 1, 2, 3, 4
  ```

## While Loops
While loops repeat as long as a condition is true.
- **Syntax**: `while condition:`
- **Example**:
  ```python
  count = 0
  while count < 3:
      print(count)
      count += 1  # Outputs: 0, 1, 2
  ```

## Break and Continue
- **Break**: Exits the loop.
- **Continue**: Skips to the next iteration.
- **Example**:
  ```python
  for i in range(10):
      if i == 5:
          break
      print(i)  # Outputs: 0, 1, 2, 3, 4
  ```"""
                        },
                        {
                            "id": "3",
                            "title": "Functions & Modules",
                            "description": "Creating functions, importing modules",
                            "topics": ["Function Definition", "Parameters", "Return Values", "Modules"],
                            "content": """# Functions & Modules
Functions and modules help you organize and reuse code effectively.

## Function Definition
Functions are defined using the `def` keyword.
- **Syntax**:
  ```python
  def function_name(parameters):
      # Code block
      return value
  ```
- **Example**:
  ```python
  def greet(name):
      return f"Hello, {name}!"
  print(greet("Alice"))  # Outputs: Hello, Alice!
  ```

## Parameters
Functions can accept parameters to process data.
- **Default Parameters**:
  ```python
  def add(a, b=10):
      return a + b
  print(add(5))      # Outputs: 15
  print(add(5, 3))   # Outputs: 8
  ```

## Return Values
Functions can return values using the `return` statement.
- **Example**:
  ```python
  def square(num):
      return num * num
  result = square(4)  # Returns: 16
  ```

## Modules
Modules are files containing Python code that can be imported.
- **Example**:
  ```python
  import math
  print(math.sqrt(16))  # Outputs: 4.0
  ```"""
                        },
                        {
                            "id": "4",
                            "title": "Data Structures",
                            "description": "Lists, dictionaries, sets, tuples",
                            "topics": ["Lists", "Dictionaries", "Sets", "Tuples", "List Comprehensions"],
                            "content": """# Data Structures
Python provides powerful built-in data structures to store and manipulate data.

## Lists
Lists are ordered, mutable collections.
- **Syntax**: `my_list = [item1, item2, ...]`
- **Example**:
  ```python
  fruits = ["apple", "banana", "orange"]
  fruits.append("grape")
  print(fruits)  # Outputs: ['apple', 'banana', 'orange', 'grape']
  ```

## Dictionaries
Dictionaries store key-value pairs.
- **Syntax**: `my_dict = {key1: value1, key2: value2}`
- **Example**:
  ```python
  student = {"name": "Alice", "age": 25}
  print(student["name"])  # Outputs: Alice
  ```

## Sets
Sets are unordered collections of unique items.
- **Syntax**: `my_set = {item1, item2}`
- **Example**:
  ```python
  unique_nums = {1, 2, 2, 3}
  print(unique_nums)  # Outputs: {1, 2, 3}
  ```

## Tuples
Tuples are ordered, immutable collections.
- **Syntax**: `my_tuple = (item1, item2)`
- **Example**:
  ```python
  point = (3, 4)
  print(point[0])  # Outputs: 3
  ```

## List Comprehensions
List comprehensions provide a concise way to create lists.
- **Syntax**: `[expression for item in iterable]`
- **Example**:
  ```python
  squares = [x**2 for x in range(5)]
  print(squares)  # Outputs: [0, 1, 4, 9, 16]
  ```"""
                        }
                        # Add other chapters as needed with the same structure
                    ]
                })
            }
            # Add other courses (e.g., machine_learning) with similar structure
        }
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            for course_id, data in courses_data.items():
                cursor.execute('''
                    INSERT OR REPLACE INTO courses 
                    (course_id, title, description, category, difficulty_level, total_chapters, course_data, created_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                    course_id,
                    data['title'],
                    data['description'],
                    data['category'],
                    data['difficulty_level'],
                    data['total_chapters'],
                    data['course_data'],
                    datetime.now()
                ))
            conn.commit()

    def create_user(self, session_data: Dict, password: str) -> bool:
        """Create a new user"""
        hashed_password = bcrypt.hashpw(password.encode('utf-8'), bcrypt.gensalt())
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            try:
                cursor.execute('''
                    INSERT INTO users (user_id, name, email, password, learning_style, avatar, created_at, updated_at, profile_data)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (session_data['user_id'], session_data['name'], session_data['email'], hashed_password.decode('utf-8'), session_data['learning_style'], session_data['avatar'], session_data['created_at'], datetime.now().isoformat(), json.dumps(session_data.get('competencies', {}))))
                conn.commit()
                return True
            except:
                return False

    def validate_user(self, email: str, password: str) -> Optional[Dict]:
        """Validate user credentials"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT * FROM users WHERE email = ?", (email,))
            user = cursor.fetchone()
            if user and bcrypt.checkpw(password.encode('utf-8'), user[3].encode('utf-8')):
                return {
                    'user_id': user[0],
                    'name': user[1],
                    'email': user[2],
                    'learning_style': user[4],
                    'avatar': user[5],
                    'created_at': user[6],
                    'profile_data': json.loads(user[8]) if user[8] else {}
                }
            return None

    def user_exists(self, email: str) -> bool:
        """Check if user exists"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT 1 FROM users WHERE email = ?", (email,))
            return cursor.fetchone() is not None

    
    def get_user_progress(self, user_id: str) -> Dict:
        """Get user progress with better structure"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute('''
                SELECT course_id, chapter_id, is_completed, is_unlocked, score, attempts, progress_data
                FROM user_progress WHERE user_id = ?
            ''', (user_id,))
            rows = cursor.fetchall()
            
            progress = {}
            for row in rows:
                course_id, chapter_id, is_completed, is_unlocked, score, attempts, progress_data_str = row
                
                if course_id not in progress:
                    progress[course_id] = {}
                
                # Parse progress data
                try:
                    progress_data = json.loads(progress_data_str) if progress_data_str else {}
                except json.JSONDecodeError:
                    progress_data = {}
                
                progress[course_id][chapter_id] = {
                    'is_completed': bool(is_completed),
                    'is_unlocked': bool(is_unlocked),
                    'score': score or 0,
                    'attempts': attempts or 0,
                    'completed_topics': progress_data.get('completed_topics', []),
                    'quiz_generated': progress_data.get('quiz_generated', False)
                }
            
            return progress

    def update_progress(self, user_id: str, course_id: str, chapter_id: str, 
                       score: int, is_completed: bool, progress_data: Dict = None) -> bool:
        """Update user's progress for a specific chapter with better handling"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                
                # Prepare progress data
                if progress_data is None:
                    progress_data = {}
                
                progress_data_str = json.dumps(progress_data)
                
                # Use INSERT OR REPLACE for cleaner upsert
                cursor.execute('''
                    INSERT OR REPLACE INTO user_progress 
                    (user_id, course_id, chapter_id, is_completed, is_unlocked, score, 
                     attempts, completion_date, progress_data, last_updated)
                    VALUES (?, ?, ?, ?, ?, ?, 
                           COALESCE((SELECT attempts FROM user_progress 
                                   WHERE user_id = ? AND course_id = ? AND chapter_id = ?), 0) + 1,
                           ?, ?, CURRENT_TIMESTAMP)
                ''', (
                    user_id, course_id, chapter_id, is_completed, True, score,
                    user_id, course_id, chapter_id,
                    datetime.now().isoformat() if is_completed else None,
                    progress_data_str
                ))
                
                # Auto-unlock next chapter if completed with good score
                if is_completed and score >= 70:
                    self._unlock_next_chapter(cursor, user_id, course_id, chapter_id)
                
                conn.commit()
                return True
                
        except Exception as e:
            print(f"Error updating progress: {e}")
            return False
    
    def save_quiz_result(self, user_id: str, course_id: str, chapter_id: str, 
                    score: int, total_questions: int, percentage: float, 
                    user_answers: dict, time_taken: int = 0, **kwargs) -> bool:
        """
        FIXED: Save quiz result with corrected signature and error handling
        """
        try:
            # Extract additional data from kwargs
            quiz_data = kwargs.get('quiz_data', {})
            evaluation = kwargs.get('evaluation', {})
            passed = kwargs.get('passed', percentage >= 70)
        
            # Ensure quiz_results table has correct schema
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
            
                # Create/update table with proper schema including 'id' column
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS quiz_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    course_id TEXT NOT NULL,
                    chapter_id TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    total_questions INTEGER NOT NULL,
                    percentage REAL NOT NULL,
                    passed BOOLEAN NOT NULL,
                    time_taken INTEGER DEFAULT 0,
                    quiz_data TEXT NOT NULL,
                    user_answers TEXT NOT NULL,
                    evaluation TEXT NOT NULL,
                    questions_metadata TEXT DEFAULT '[]',
                    timestamp TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
                ''')
            
                # Check if we need to add missing columns to existing table
                cursor.execute("PRAGMA table_info(quiz_results)")
                columns = [column[1] for column in cursor.fetchall()]
            
                # Add missing columns if needed
                if 'id' not in columns:
                    cursor.execute('ALTER TABLE quiz_results ADD COLUMN id INTEGER PRIMARY KEY AUTOINCREMENT')
                if 'timestamp' not in columns:
                    cursor.execute('ALTER TABLE quiz_results ADD COLUMN timestamp TEXT NOT NULL DEFAULT ""')
                if 'questions_metadata' not in columns:
                    cursor.execute('ALTER TABLE quiz_results ADD COLUMN questions_metadata TEXT DEFAULT "[]"')
            
                # Prepare data for insertion
                questions_metadata = evaluation.get('question_details', evaluation.get('questions_metadata', []))
                timestamp = datetime.now().isoformat()
            
                # Insert the quiz result
                cursor.execute('''
                INSERT INTO quiz_results (
                    user_id, course_id, chapter_id, score, total_questions, 
                    percentage, passed, time_taken, quiz_data, user_answers, 
                    evaluation, questions_metadata, timestamp, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ''', (
                user_id, course_id, chapter_id, score, total_questions,
                percentage, passed, time_taken,
                json.dumps(quiz_data),
                json.dumps(user_answers),
                json.dumps(evaluation),
                json.dumps(questions_metadata),
                timestamp,
                timestamp  # created_at same as timestamp
            ))
            
                conn.commit()
                logger.info(f"Quiz result saved successfully for user {user_id}, course {course_id}, chapter {chapter_id}")
                return True
        
        except Exception as e:
            logger.error(f"Error saving quiz result: {str(e)}")
            logger.exception("Full traceback:")
            return False
 

    
    def get_quiz_history(self, user_id: str, limit: int = 10) -> List[Dict[str, Any]]:
        """FIXED: Get user's quiz history with proper error handling and schema validation"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
            
                # First ensure the table exists and has the right schema
                cursor.execute('''
                CREATE TABLE IF NOT EXISTS quiz_results (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    course_id TEXT NOT NULL,
                    chapter_id TEXT NOT NULL,
                    score INTEGER NOT NULL,
                    total_questions INTEGER NOT NULL,
                    percentage REAL NOT NULL,
                    passed BOOLEAN NOT NULL,
                    time_taken INTEGER DEFAULT 0,
                    quiz_data TEXT NOT NULL,
                    user_answers TEXT NOT NULL,
                    evaluation TEXT NOT NULL,
                    questions_metadata TEXT DEFAULT '[]',
                    timestamp TEXT NOT NULL,
                    created_at TEXT DEFAULT CURRENT_TIMESTAMP,
                    FOREIGN KEY (user_id) REFERENCES users (user_id)
                )
                ''')
            
                # Check existing columns
                cursor.execute("PRAGMA table_info(quiz_results)")
                columns = [column[1] for column in cursor.fetchall()]
            
                # Build SELECT query based on available columns
                select_fields = ['user_id', 'course_id', 'chapter_id', 'score', 'total_questions', 'percentage']
            
                if 'id' in columns:
                    select_fields.insert(0, 'id')
                if 'passed' in columns:
                    select_fields.append('passed')
                if 'time_taken' in columns:
                    select_fields.append('time_taken')
                if 'quiz_data' in columns:
                    select_fields.append('quiz_data')
                if 'user_answers' in columns:
                    select_fields.append('user_answers')
                if 'evaluation' in columns:
                    select_fields.append('evaluation')
                if 'questions_metadata' in columns:
                    select_fields.append('questions_metadata')
                if 'timestamp' in columns:
                    select_fields.append('timestamp')
                if 'created_at' in columns:
                    select_fields.append('created_at')
            
                query = f'''
                SELECT {', '.join(select_fields)}
                FROM quiz_results 
                WHERE user_id = ? 
                ORDER BY {('created_at' if 'created_at' in columns else 'timestamp' if 'timestamp' in columns else 'id')} DESC 
                LIMIT ?
                '''
            
                cursor.execute(query, (user_id, limit))
                rows = cursor.fetchall()
            
                history = []
                for row in rows:
                    try:
                        # Map fields based on what was selected
                        result = {}
                        for i, field in enumerate(select_fields):
                            if field in ['quiz_data', 'user_answers', 'evaluation', 'questions_metadata']:
                                try:
                                    result[field] = json.loads(row[i]) if row[i] else ({} if field != 'questions_metadata' else [])
                                except json.JSONDecodeError:
                                    result[field] = {} if field != 'questions_metadata' else []
                            elif field == 'passed':
                                result[field] = bool(row[i]) if row[i] is not None else False
                            else:
                                result[field] = row[i]
                    
                        # Ensure required fields exist with defaults
                        result.setdefault('id', result.get('id', 0))
                        result.setdefault('passed', result.get('percentage', 0) >= 70)
                        result.setdefault('time_taken', 0)
                        result.setdefault('quiz_data', {})
                        result.setdefault('user_answers', {})
                        result.setdefault('evaluation', {})
                        result.setdefault('questions_metadata', [])
                        result.setdefault('timestamp', result.get('created_at', datetime.now().isoformat()))
                    
                        # Add derived fields for compatibility
                        result['result_id'] = result['id']
                    
                        history.append(result)
                    
                    except (json.JSONDecodeError, IndexError) as e:
                        logger.warning(f"Skipping malformed quiz result: {e}")
                        continue
            
                return history
        
        except Exception as e:
            logger.error(f"Error getting quiz history: {e}")
            logger.exception("Full traceback:")
            return []
    
    def add_notification(self, user_id: str, title: str, message: str, 
                        notification_type: str = 'info') -> bool:
        """Add a notification for the user"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO notifications (user_id, title, message, type, created_at)
                    VALUES (?, ?, ?, ?, ?)
                ''', (user_id, title, message, notification_type, datetime.now()))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error adding notification: {e}")
            return False
    
    def get_notifications(self, user_id: str, limit: int = 20) -> List[Dict[str, Any]]:
        """Get user's notifications"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT * FROM notifications 
                    WHERE user_id = ? 
                    ORDER BY created_at DESC 
                    LIMIT ?
                ''', (user_id, limit))
                rows = cursor.fetchall()
                
                notifications = []
                for row in rows:
                    notification = {
                        'notification_id': row[0],
                        'title': row[2],
                        'message': row[3],
                        'type': row[4],
                        'is_read': bool(row[5]),
                        'created_at': row[6]
                    }
                    notifications.append(notification)
                
                return notifications
        except Exception as e:
            print(f"Error getting notifications: {e}")
            return []

    
    def get_stored_quiz(self, user_id, course_id, chapter_id):
        """Retrieve a stored quiz for a user, course, and chapter."""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT quiz_data FROM quizzes 
                    WHERE user_id = ? AND course_id = ? AND chapter_id = ?
                    ORDER BY created_at DESC LIMIT 1
                """, (user_id, course_id, chapter_id))
                result = cursor.fetchone()
                
                if result:
                    quiz_data = json.loads(result[0])
                    logger.info(f"Retrieved stored quiz for user {user_id}, course {course_id}, chapter {chapter_id}")
                    return quiz_data
                else:
                    logger.info(f"No stored quiz found for user {user_id}, course {course_id}, chapter {chapter_id}")
                    return None
        except Exception as e:
            logger.error(f"Error retrieving stored quiz: {str(e)}")
            return None


    def get_quiz_results(self, user_id: str, course_id: str = None, chapter_id: str = None) -> List[Dict[str, Any]]:
        """Get quiz results with optional filtering"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
            
                # Build query based on filters
                query = """
                SELECT id, user_id, course_id, chapter_id, score, total_questions,
                       percentage, passed, time_taken, quiz_data, user_answers,
                       evaluation, questions_metadata, timestamp
                FROM quiz_results 
                WHERE user_id = ?
                """
                params = [user_id]
            
                if course_id:
                    query += " AND course_id = ?"
                    params.append(course_id)
                
                if chapter_id:
                    query += " AND chapter_id = ?"
                    params.append(chapter_id)
                
                query += " ORDER BY timestamp DESC"
            
                cursor.execute(query, params)
            
                results = []
                for row in cursor.fetchall():
                    try:
                        result = {
                        'id': row[0],
                        'user_id': row[1],
                        'course_id': row[2],
                        'chapter_id': row[3],
                        'score': row[4],
                        'total_questions': row[5],
                        'percentage': row[6],
                        'passed': bool(row[7]),
                        'time_taken': row[8],
                        'quiz_data': json.loads(row[9]) if row[9] else {},
                        'user_answers': json.loads(row[10]) if row[10] else {},
                        'evaluation': json.loads(row[11]) if row[11] else {},
                        'questions_metadata': json.loads(row[12]) if row[12] else [],
                        'timestamp': row[13]
                        }
                        results.append(result)
                    except (json.JSONDecodeError, IndexError) as e:
                        logger.warning(f"Skipping malformed quiz result record: {e}")
                        continue
            
                return results
            
        except Exception as e:
            logger.error(f"Error retrieving quiz results: {str(e)}")
            return []

    def get_topic_content(self, course_id: str, chapter_id: str) -> Dict[str, Any]:
      """Enhanced fetch chapter content for AI quiz generation and display with better error handling"""
      try:
        with sqlite3.connect(self.db_path) as conn:
              cursor = conn.cursor()
              cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
              row = cursor.fetchone()
            
              if not row:
                print(f"Course not found: {course_id}")
                return {
                    "content": "", 
                    "error": f"Course {course_id} not found",
                    "chapter_info": None
                }
            
              try:
                  course_data = json.loads(row[0])
              except json.JSONDecodeError as e:
                print(f"JSON parsing error for course {course_id}: {e}")
                return {
                    "content": "", 
                    "error": "Invalid course data format",
                    "chapter_info": None
                }
            
              chapters = course_data.get('chapters', [])
              if not chapters:
                  print(f"No chapters found for course {course_id}")
                  return {
                    "content": "", 
                    "error": "No chapters available",
                    "chapter_info": None
                }
            
            # Find the specific chapter
              chapter = next((ch for ch in chapters if ch['id'] == chapter_id), None)
              if not chapter:
                print(f"Chapter {chapter_id} not found in course {course_id}")
                return {
                    "content": "", 
                    "error": f"Chapter {chapter_id} not found",
                    "chapter_info": None
                }
            
            # Prioritize detailed_content for AI quiz generation, fall back to content
              content = chapter.get('detailed_content', chapter.get('content', ''))
            
              if not content or len(content.strip()) < 50:  # Minimum content threshold
                print(f"Insufficient content for course {course_id}, chapter {chapter_id}")
                return {
                    "content": content or "", 
                    "error": "Insufficient chapter content for quiz generation",
                    "chapter_info": {
                        'title': chapter.get('title', 'Unknown Chapter'),
                        'topics': chapter.get('topics', []),
                        'difficulty': chapter.get('difficulty', 'unknown')
                    }
                }
            
            # Return successful result with chapter metadata
              return {
                "content": content, 
                "error": None,
                "chapter_info": {
                    'title': chapter.get('title', 'Unknown Chapter'),
                    'topics': chapter.get('topics', []),
                    'difficulty': chapter.get('difficulty', 'beginner'),
                    'duration': chapter.get('duration', 'Unknown'),
                    'description': chapter.get('description', ''),
                    'has_detailed_content': bool(chapter.get('detailed_content'))
                }
            }
    
      except sqlite3.Error as e:
        print(f"Database error for course {course_id}, chapter {chapter_id}: {e}")
        return {
            "content": "", 
            "error": f"Database error: {str(e)}",
            "chapter_info": None
        }
      except Exception as e:
        print(f"Unexpected error for course {course_id}, chapter {chapter_id}: {e}")
        return {
            "content": "", 
            "error": f"Unexpected error: {str(e)}",
            "chapter_info": None
        }



    def get_content_for_display(self, course_id: str, chapter_id: str) -> Dict[str, Any]:
      """Get content specifically formatted for display in the chapter component"""
      content_result = self.get_topic_content(course_id, chapter_id)
    
      if content_result.get('error'):
        return content_result
    
      content = content_result.get('content', '')
      chapter_info = content_result.get('chapter_info', {})
    
    # Analyze content structure for display optimization
      content_analysis = {
        'has_main_headers': '# ' in content,
        'has_sub_headers': '## ' in content,
        'has_code_blocks': '```' in content,
        'line_count': len(content.split('\n')),
        'word_count': len(content.split()),
        'estimated_read_time': max(1, len(content.split()) // 200)  # ~200 WPM
    }
    
      return {
        "content": content,
        "error": None,
        "chapter_info": chapter_info,
        "content_analysis": content_analysis,
        "display_ready": content_analysis['has_main_headers'] or content_analysis['has_sub_headers']
    }


    def get_course_chapter_metadata(self, course_id: str, chapter_id: str = None) -> Dict[str, Any]:
      """Get comprehensive course and chapter metadata for enhanced display"""
      try:
          with sqlite3.connect(self.db_path) as conn:
              cursor = conn.cursor()
              cursor.execute("""
                SELECT title, description, category, difficulty_level, course_data 
                FROM courses WHERE course_id = ?
            """, (course_id,))
              row = cursor.fetchone()
            
              if not row:
                return {"error": f"Course {course_id} not found"}
            
              course_title, course_desc, category, difficulty, course_data_str = row
            
              try:
                  course_data = json.loads(course_data_str)
              except json.JSONDecodeError:
                return {"error": "Invalid course data format"}
            
              result = {
                "course_info": {
                    "course_id": course_id,
                    "title": course_title,
                    "description": course_desc,
                    "category": category,
                    "difficulty_level": difficulty,
                    "icon": course_data.get('icon', 'fas fa-book'),
                    "color": course_data.get('color', '#667eea'),
                    "duration": course_data.get('duration', 'Unknown')
                },
                "chapters": course_data.get('chapters', [])
            }
            
            # If specific chapter requested, add chapter details
              if chapter_id:
                  chapter = next((ch for ch in course_data.get('chapters', []) 
                               if ch['id'] == chapter_id), None)
                  if chapter:
                      result["current_chapter"] = {
                        "id": chapter['id'],
                        "title": chapter['title'],
                        "description": chapter.get('description', ''),
                        "topics": chapter.get('topics', []),
                        "difficulty": chapter.get('difficulty', 'beginner'),
                        "duration": chapter.get('duration', 'Unknown'),
                        "has_content": bool(chapter.get('detailed_content') or chapter.get('content')),
                        "content_length": len(chapter.get('detailed_content', chapter.get('content', '')))
                    }
                  else:
                    result["error"] = f"Chapter {chapter_id} not found"
            
              return result
    
      except Exception as e:
          print(f"Error getting course metadata: {e}")
          return {"error": f"Database error: {str(e)}"}


    def get_chapter_progress_with_content_status(self, user_id: str, course_id: str, chapter_id: str) -> Dict[str, Any]:
      """Get chapter progress along with content availability status"""
    # Get existing progress
      progress = self.get_user_progress(user_id)
      chapter_progress = progress.get(course_id, {}).get(chapter_id, {
        'is_completed': False,
        'is_unlocked': False,
        'score': 0,
        'attempts': 0,
        'completed_topics': [],
        'quiz_generated': False
    })
    
    # Get content validation
      content_validation = self.validate_quiz_content_availability(course_id, chapter_id)
    
    # Get chapter metadata
      metadata_result = self.get_course_chapter_metadata(course_id, chapter_id)
      chapter_info = metadata_result.get('current_chapter', {})
    
      return {
        "progress": chapter_progress,
        "content_status": content_validation,
        "chapter_info": chapter_info,
        "quiz_ready": (
            content_validation.get('is_valid', False) and
            len(chapter_progress.get('completed_topics', [])) == len(chapter_info.get('topics', []))
        )
    }


    def validate_quiz_content_availability(self, course_id: str, chapter_id: str) -> Dict[str, Any]:
      """Validate if content is suitable for quiz generation"""
      content_result = self.get_topic_content(course_id, chapter_id)
    
      if content_result.get('error'):
        return {
            "is_valid": False,
            "reason": content_result['error'],
            "content_length": 0
        }
    
      content = content_result.get('content', '')
      content_length = len(content.strip())
    
    # Validation criteria
      min_length = 200  # Minimum characters for meaningful quiz generation
      has_structured_content = bool(
        '# ' in content or  # Has headers
        '## ' in content or  # Has subheaders
        '```' in content or  # Has code blocks
        len(content.split('\n')) > 10  # Has sufficient lines
    )
    
      chapter_info = content_result.get('chapter_info', {})
      topics = chapter_info.get('topics', [])
    
      is_valid = (
        content_length >= min_length and
        (has_structured_content or len(topics) > 0)
    )
    
      return {
        "is_valid": is_valid,
        "content_length": content_length,
        "has_structured_content": has_structured_content,
        "topic_count": len(topics),
        "topics": topics,
        "reason": None if is_valid else "Insufficient or unstructured content for quiz generation",
        "recommendations": [] if is_valid else [
            "Content should be at least 200 characters",
            "Content should have structured sections or topics",
            "Consider adding more detailed explanations"
        ]
    }


    def store_quiz(self, user_id: str, course_id: str, chapter_id: str, quiz_data: Dict[str, Any]) -> bool:
        """Store generated quiz in the database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    INSERT INTO quizzes (user_id, course_id, chapter_id, quiz_data, created_at)
                    VALUES (?, ?, ?, ?, ?)
                ''', (
                    user_id, course_id, chapter_id, json.dumps(quiz_data), datetime.now()
                ))
                conn.commit()
                return True
        except Exception as e:
            print(f"Error storing quiz: {e}")
            return False
        
    
    def check_unattempted_quizzes(self, user_id: str) -> List[Dict[str, Any]]:
        """Check for chapters with generated quizzes that haven't been attempted"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                cursor.execute('''
                    SELECT up.course_id, up.chapter_id, c.title, JSON_EXTRACT(c.course_data, '$.chapters') as chapters
                    FROM user_progress up
                    JOIN courses c ON up.course_id = c.course_id
                    WHERE up.user_id = ? 
                    AND up.is_completed = TRUE
                    AND JSON_EXTRACT(up.progress_data, '$.quiz_generated') = TRUE
                    AND NOT EXISTS (
                        SELECT 1 FROM quiz_results qr 
                        WHERE qr.user_id = up.user_id 
                        AND qr.course_id = up.course_id 
                        AND qr.chapter_id = up.chapter_id
                    )
                ''', (user_id,))
                rows = cursor.fetchall()
                result = []
                for row in rows:
                    course_id, chapter_id, course_title, chapters_json = row
                    chapters = json.loads(chapters_json)
                    chapter = next((ch for ch in chapters if ch['id'] == chapter_id), None)
                    if chapter:
                        result.append({
                            'course_id': course_id,
                            'chapter_id': chapter_id,
                            'course_title': course_title,
                            'chapter_title': chapter['title']
                        })
                return result
        except Exception as e:
            print(f"Error checking unattempted quizzes: {e}")
            return []



    def update_course_content(self, course_id: str, chapter_id: str, new_content: str, content_type: str = 'detailed_content') -> bool:
      """Update chapter content in the database"""
      try:
          with sqlite3.connect(self.db_path) as conn:
              cursor = conn.cursor()
              cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
              row = cursor.fetchone()
            
              if not row:
                  return False
            
              course_data = json.loads(row[0])
              chapters = course_data.get('chapters', [])
            
            # Find and update the chapter
              for chapter in chapters:
                  if chapter['id'] == chapter_id:
                      chapter[content_type] = new_content
                      break
              else:
                  return False  # Chapter not found
            
            # Update the database
              cursor.execute(
                "UPDATE courses SET course_data = ? WHERE course_id = ?",
                (json.dumps(course_data), course_id)
            )
              conn.commit()
              return True
    
      except Exception as e:
          print(f"Error updating course content: {e}")
          return False
    
    def _unlock_next_chapter(self, cursor, user_id: str, course_id: str, current_chapter_id: str):
      """Helper method to unlock the next chapter when current is completed"""
      try:
        # Get course data to find next chapter
          cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
          row = cursor.fetchone()
        
          if not row:
              return
        
          course_data = json.loads(row[0])
          chapters = course_data.get('chapters', [])
        
        # Find current chapter index
          current_index = next((i for i, ch in enumerate(chapters) if ch['id'] == current_chapter_id), -1)
        
          if current_index >= 0 and current_index + 1 < len(chapters):
            next_chapter = chapters[current_index + 1]
            next_chapter_id = next_chapter['id']
            
            # Unlock next chapter
            cursor.execute('''
                INSERT OR REPLACE INTO user_progress 
                (user_id, course_id, chapter_id, is_completed, is_unlocked, score, 
                 attempts, progress_data, last_updated)
                VALUES (?, ?, ?, FALSE, TRUE, 0, 0, '{}', CURRENT_TIMESTAMP)
            ''', (user_id, course_id, next_chapter_id))
            
            print(f"Unlocked next chapter: {next_chapter_id} for user {user_id}")
    
      except Exception as e:
        print(f"Error unlocking next chapter: {e}")



    def get_available_courses_with_content_status(self) -> List[Dict[str, Any]]:
      """Get all courses with content availability status"""
      try:
          with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT course_id, title, description, category, difficulty_level, 
                       total_chapters, course_data, created_at 
                FROM courses ORDER BY created_at DESC
            """)
            rows = cursor.fetchall()
            
            courses = []
            for row in rows:
                course_id, title, desc, category, difficulty, total_chapters, course_data_str, created_at = row
                
                try:
                    course_data = json.loads(course_data_str)
                    chapters = course_data.get('chapters', [])
                    
                    # Analyze content availability
                    content_stats = {
                        'total_chapters': len(chapters),
                        'chapters_with_content': 0,
                        'chapters_with_detailed_content': 0,
                        'quiz_ready_chapters': 0
                    }
                    
                    for chapter in chapters:
                        has_content = bool(chapter.get('content') or chapter.get('detailed_content'))
                        has_detailed = bool(chapter.get('detailed_content'))
                        detailed_content = chapter.get('detailed_content', chapter.get('content', ''))
                        is_quiz_ready = len(detailed_content.strip()) >= 200
                        
                        if has_content:
                            content_stats['chapters_with_content'] += 1
                        if has_detailed:
                            content_stats['chapters_with_detailed_content'] += 1
                        if is_quiz_ready:
                            content_stats['quiz_ready_chapters'] += 1
                    
                    courses.append({
                        'course_id': course_id,
                        'title': title,
                        'description': desc,
                        'category': category,
                        'difficulty_level': difficulty,
                        'icon': course_data.get('icon', 'fas fa-book'),
                        'color': course_data.get('color', '#667eea'),
                        'duration': course_data.get('duration', 'Unknown'),
                        'total_chapters': total_chapters,
                        'content_stats': content_stats,
                        'created_at': created_at
                    })
                
                except json.JSONDecodeError:
                    print(f"Skipping course {course_id} due to invalid JSON")
                    continue
            
            return courses
    
      except Exception as e:
        print(f"Error getting courses with content status: {e}")
        return []


    def get_user_profile(self, user_id: str) -> Dict[str, Any]:
        """Fetch user profile for AI personalization"""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT profile_data FROM users WHERE user_id = ?", (user_id,))
            row = cursor.fetchone()
            return json.loads(row[0]) if row and row[0] else {}
        

def get_topic_content(self, course_id: str, chapter_id: str) -> Dict[str, Any]:
    """Enhanced fetch chapter content with comprehensive error handling and validation"""
    try:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT course_data FROM courses WHERE course_id = ?", (course_id,))
            row = cursor.fetchone()
            
            if not row:
                print(f"Course not found: {course_id}")
                return {
                    "content": "", 
                    "error": f"Course {course_id} not found",
                    "chapter_info": None
                }
            
            try:
                course_data = json.loads(row[0])
                print(f"Successfully parsed course data for {course_id}")
            except json.JSONDecodeError as e:
                print(f"JSON parsing error for course {course_id}: {e}")
                return {
                    "content": "", 
                    "error": "Invalid course data format",
                    "chapter_info": None
                }
            
            chapters = course_data.get('chapters', [])
            if not chapters:
                print(f"No chapters found for course {course_id}")
                return {
                    "content": "", 
                    "error": "No chapters available",
                    "chapter_info": None
                }
            
            # Find the specific chapter
            chapter = next((ch for ch in chapters if ch['id'] == chapter_id), None)
            if not chapter:
                print(f"Chapter {chapter_id} not found in course {course_id}")
                available_chapters = [ch.get('id', 'unknown') for ch in chapters]
                print(f"Available chapters: {available_chapters}")
                return {
                    "content": "", 
                    "error": f"Chapter {chapter_id} not found",
                    "chapter_info": None
                }
            
            # Prioritize detailed_content for display and AI quiz generation
            detailed_content = chapter.get('detailed_content', '')
            basic_content = chapter.get('content', '')
            
            # Choose the best available content
            if detailed_content and detailed_content.strip():
                content = detailed_content
                content_source = 'detailed_content'
            elif basic_content and basic_content.strip():
                content = basic_content
                content_source = 'basic_content'
            else:
                content = ''
                content_source = 'none'
            
            print(f"Content retrieval for {course_id}/{chapter_id}:")
            print(f"  - Source: {content_source}")
            print(f"  - Length: {len(content) if content else 0}")
            
            # Enhanced content validation
            if not content or len(content.strip()) < 10:
                print(f"Insufficient content for course {course_id}, chapter {chapter_id}")
                return {
                    "content": content or "", 
                    "error": "Insufficient chapter content available",
                    "chapter_info": {
                        'title': chapter.get('title', 'Unknown Chapter'),
                        'topics': chapter.get('topics', []),
                        'difficulty': chapter.get('difficulty', 'unknown'),
                        'has_detailed_content': bool(detailed_content),
                        'has_basic_content': bool(basic_content),
                        'content_source': content_source
                    }
                }
            
            # Return successful result with comprehensive chapter metadata
            return {
                "content": content, 
                "error": None,
                "chapter_info": {
                    'title': chapter.get('title', 'Unknown Chapter'),
                    'topics': chapter.get('topics', []),
                    'difficulty': chapter.get('difficulty', 'beginner'),
                    'duration': chapter.get('duration', 'Unknown'),
                    'description': chapter.get('description', ''),
                    'has_detailed_content': bool(detailed_content),
                    'has_basic_content': bool(basic_content),
                    'content_source': content_source,
                    'content_length': len(content)
                }
            }
    
    except sqlite3.Error as e:
        print(f"Database error for course {course_id}, chapter {chapter_id}: {e}")
        return {
            "content": "", 
            "error": f"Database error: {str(e)}",
            "chapter_info": None
        }
    except Exception as e:
        print(f"Unexpected error for course {course_id}, chapter {chapter_id}: {e}")
        return {
            "content": "", 
            "error": f"Unexpected error: {str(e)}",
            "chapter_info": None
        }


def debug_course_structure(self, course_id: str) -> Dict[str, Any]:
    """Debug method to inspect course structure and content availability"""
    try:
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            cursor.execute("SELECT title, course_data FROM courses WHERE course_id = ?", (course_id,))
            row = cursor.fetchone()
            
            if not row:
                return {"error": f"Course {course_id} not found"}
            
            course_title, course_data_str = row
            try:
                course_data = json.loads(course_data_str)
            except json.JSONDecodeError as e:
                return {"error": f"JSON parsing error: {e}"}
            
            chapters = course_data.get('chapters', [])
            debug_info = {
                "course_title": course_title,
                "total_chapters": len(chapters),
                "chapters": []
            }
            
            for chapter in chapters:
                chapter_info = {
                    "id": chapter.get('id', 'unknown'),
                    "title": chapter.get('title', 'Untitled'),
                    "has_content": bool(chapter.get('content')),
                    "has_detailed_content": bool(chapter.get('detailed_content')),
                    "content_length": len(chapter.get('content', '')),
                    "detailed_content_length": len(chapter.get('detailed_content', '')),
                    "topics_count": len(chapter.get('topics', [])),
                    "topics": chapter.get('topics', [])
                }
                debug_info["chapters"].append(chapter_info)
            
            return debug_info
            
    except Exception as e:
        return {"error": f"Debug error: {str(e)}"}


def validate_and_repair_content(self, course_id: str, chapter_id: str) -> Dict[str, Any]:
    """Validate content and suggest repairs if needed"""
    content_result = self.get_topic_content(course_id, chapter_id)
    
    if content_result.get('error'):
        return content_result
    
    content = content_result.get('content', '')
    chapter_info = content_result.get('chapter_info', {})
    
    # Validation checks
    validation_results = {
        'is_valid': True,
        'issues': [],
        'suggestions': [],
        'content_quality': 'good'
    }
    
    # Check content length
    if len(content) < 100:
        validation_results['issues'].append('Content too short')
        validation_results['suggestions'].append('Add more detailed explanations')
        validation_results['content_quality'] = 'poor'
        validation_results['is_valid'] = False
    elif len(content) < 200:
        validation_results['issues'].append('Content could be more comprehensive')
        validation_results['suggestions'].append('Consider adding examples and code blocks')
        validation_results['content_quality'] = 'fair'
    
    # Check for structure
    if not re.search(r'^#+\s+', content, re.MULTILINE):
        validation_results['issues'].append('No headers found')
        validation_results['suggestions'].append('Add section headers using # or ##')
    
    # Check for code examples
    if 'programming' in course_id.lower() and not re.search(r'```', content):
        validation_results['issues'].append('No code examples found')
        validation_results['suggestions'].append('Add code examples with ``` blocks')
    
    # Check for practical examples
    if not re.search(r'example|Example', content, re.IGNORECASE):
        validation_results['issues'].append('No examples found')
        validation_results['suggestions'].append('Add practical examples to illustrate concepts')
    
    return {
        'content': content,
        'chapter_info': chapter_info,
        'validation': validation_results,
        'error': None
    }


# Test method to verify content retrieval
def test_content_retrieval(self, course_id: str = "python_programming", chapter_id: str = "1") -> Dict[str, Any]:
    """Test content retrieval for debugging purposes"""
    print(f"Testing content retrieval for {course_id}/{chapter_id}")
    
    # Test basic retrieval
    content_result = self.get_topic_content(course_id, chapter_id)
    print(f"Basic retrieval result: {content_result.keys()}")
    
    # Test debug info
    debug_info = self.debug_course_structure(course_id)
    print(f"Debug info: {debug_info}")
    
    # Test validation
    validation_result = self.validate_and_repair_content(course_id, chapter_id)
    print(f"Validation result: {validation_result.get('validation', {})}")
    
    return {
        'content_result': content_result,
        'debug_info': debug_info,
        'validation_result': validation_result
    }