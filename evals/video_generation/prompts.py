"""Task-conditioned prompt construction for robot video generation."""

from collections import defaultdict


def build_task_prompt(config, task, subtask):
    task_name = task.split("-", 1)[-1].replace("_", " ").replace("-", " ")
    task_descriptions = config.get("task_descriptions", {})
    subtask_descriptions = config.get("subtask_descriptions", {})
    extra_fields = {key: value for key, value in config.items() if isinstance(value, str)}
    values = defaultdict(
        str,
        {
            **extra_fields,
            "task": task,
            "task_name": task_name,
            "task_description": "",
            "subtask": subtask,
            "subtask_description": subtask_descriptions.get(subtask, subtask.replace("-", " ")),
            "robot_description": config.get("robot_description", "a robot manipulator"),
            "object_description": config.get("object_description", "the visible graspable object"),
        },
    )
    task_description = task_descriptions.get(task, task_name)
    subtask_description = subtask_descriptions.get(subtask, subtask.replace("-", " "))
    values["task_description"] = task_description.format_map(values)
    values["subtask_description"] = subtask_description.format_map(values)
    template = config.get(
        "prompt_template",
        "A continuous fixed-camera video of {robot_description}. "
        "Task: {task_description}. Current stage: {subtask_description}. "
        "Show one plausible, physically continuous manipulation sequence.",
    )
    return template.format_map(values)