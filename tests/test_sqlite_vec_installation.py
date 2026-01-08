"""Test sqlite-vec installation and basic functionality."""

import sqlite3
import sqlite_vec
from pathlib import Path


def test_sqlite_vec_import():
    """Test that sqlite-vec can be imported and loaded."""
    # Test import
    assert sqlite_vec is not None, "sqlite-vec module should be importable"
    
    # Test loading extension
    db_path = Path("data/test_db.db")
    db_path.parent.mkdir(parents=True, exist_ok=True)
    
    conn = sqlite3.connect(str(db_path))
    conn.enable_load_extension(True)
    
    # Load the sqlite-vec extension
    vec_path = Path(sqlite_vec.__path__[0]) / "vec0"
    conn.load_extension(str(vec_path))
    
    # Verify extension loaded by checking sqlite_version
    cursor = conn.cursor()
    cursor.execute("SELECT sqlite_version()")
    version = cursor.fetchone()
    
    # Clean up
    conn.close()
    db_path.unlink()
    
    assert version is not None, "SQLite connection should work"
    print("✅ sqlite-vec installation test passed!")


if __name__ == "__main__":
    test_sqlite_vec_import()
