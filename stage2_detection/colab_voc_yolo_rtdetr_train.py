"""Safe VOC entry point. See README_SAFE_PIPELINE.md before running."""
from voc_training import main, prepare_yolo_format_data, YOLO31ChTrainer, RTDETR31ChTrainer

if __name__ == '__main__':
    main()
