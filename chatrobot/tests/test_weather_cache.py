from __future__ import annotations

import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("SCOPEMEM_PROFILE", "balanced")


from cognitive_module.main import WeatherCache  # noqa: E402


def test_weather_cache_formats_zero_weather_code_as_clear(tmp_path):
    cache = WeatherCache(tmp_path / "weather_cache.json")
    now = datetime.now(ZoneInfo("Asia/Shanghai"))
    hour_label = now.strftime("%Y-%m-%dT%H:00")
    day_label = now.strftime("%Y-%m-%d")
    item = {
        "city": "上海",
        "provider": "open-meteo",
        "updated_at": datetime.now(timezone.utc).isoformat(),
        "coords": {"timezone": "Asia/Shanghai"},
        "raw": {
            "hourly": {
                "time": [hour_label],
                "temperature_2m": [26],
                "relative_humidity_2m": [52],
                "precipitation_probability": [2],
                "precipitation": [0],
                "weather_code": [0],
                "wind_speed_10m": [10.1],
            },
            "daily": {
                "time": [day_label],
                "temperature_2m_max": [30],
                "temperature_2m_min": [18],
                "precipitation_probability_max": [2],
                "weather_code": [0],
            },
        },
    }

    result = cache._format_lookup(item, "today")

    assert result is not None
    assert "晴" in result["answer"]
    assert "天气未知" not in result["answer"]
