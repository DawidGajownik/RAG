import json
from pathlib import Path
from typing import List


class JsonUtils:
    @classmethod
    def object_to_dict(cls, objects: List) -> List[dict]:
        json_chunks = [
            {k: str(v) if isinstance(v, Path) else v for k, v in vars(obj).items()}
            for obj in objects if obj
        ]
        return json_chunks

    @classmethod
    def save_dict_to_json(cls, chunks: List, output_file: str) -> None:
        json_chunks = cls.object_to_dict(chunks)
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(json_chunks, f, ensure_ascii=False, indent=4)

    @classmethod
    def load_records_from_json(
        cls, input_file: str | Path
    ) -> List[dict[str, object]]:
        """Load a JSON array containing objects."""
        with Path(input_file).open("r", encoding="utf-8") as file:
            data: object = json.load(file)

        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list in {input_file}")

        records: List[dict[str, object]] = []
        for index, item in enumerate(data):
            if not isinstance(item, dict) or not all(
                isinstance(key, str) for key in item
            ):
                raise ValueError(
                    f"Expected a JSON object at index {index} in {input_file}"
                )
            records.append({key: value for key, value in item.items()})

        return records
