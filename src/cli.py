"""
Command-line interface for the Meeting Summary + Tasks system.
"""

import click
import logging
from pathlib import Path
from pipeline import MeetingPipeline

logger = logging.getLogger(__name__)


@click.group()
def cli():
    """Meeting Summary + Tasks System - Extract summaries and action items from meeting transcripts."""
    pass


@cli.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--config', '-c', default='config.yaml', help='Path to configuration file')
@click.option('--output-dir', '-o', default='output', help='Output directory')
def process(input_file, config, output_dir):
    """
    Process a meeting transcript and generate summary + tasks.
    
    INPUT_FILE: Path to JSON file containing meeting transcript
    """
    click.echo(f"Processing: {input_file}")
    click.echo(f"Config: {config}")
    click.echo(f"Output dir: {output_dir}")
    
    try:
        # Initialize pipeline
        pipeline = MeetingPipeline(config_path=config)
        
        # Process transcript
        output = pipeline.process_from_file(input_file)
        
        # Save output
        pipeline.save_output(output, output_dir)
        
        # Print summary
        click.echo("\n" + "=" * 80)
        click.echo("PROCESSING COMPLETE")
        click.echo("=" * 80)
        click.echo(f"Meeting ID: {output.meeting_id}")
        click.echo(f"Tasks extracted: {len(output.structured_tasks)}")
        click.echo(f"Summary length: {len(output.final_summary.split())} words")
        click.echo(f"\nOutputs saved to: {output_dir}")
        
        # Show top 3 tasks
        if output.structured_tasks:
            click.echo("\nTop Action Items:")
            for i, task in enumerate(output.structured_tasks[:3], 1):
                click.echo(f"  {i}. {task.task_text_canonical}")
                if task.owner:
                    click.echo(f"     Owner: {task.owner}")
                if task.due_date:
                    click.echo(f"     Due: {task.due_date}")
        
    except Exception as e:
        click.echo(f"Error processing transcript: {e}", err=True)
        logger.exception("Pipeline error")
        raise click.Abort()


@cli.command()
@click.argument('input_dir', type=click.Path(exists=True))
@click.option('--config', '-c', default='config.yaml', help='Path to configuration file')
@click.option('--output-dir', '-o', default='output_batch', help='Output directory')
@click.option('--pattern', '-p', default='*.json', help='File pattern to match')
def batch(input_dir, config, output_dir, pattern):
    """
    Process multiple meeting transcripts in batch.
    
    INPUT_DIR: Directory containing JSON transcript files
    """
    from pathlib import Path
    
    input_path = Path(input_dir)
    files = list(input_path.glob(pattern))
    
    if not files:
        click.echo(f"No files matching '{pattern}' found in {input_dir}")
        return
    
    click.echo(f"Found {len(files)} files to process")
    
    # Initialize pipeline once
    pipeline = MeetingPipeline(config_path=config)
    
    success_count = 0
    error_count = 0
    
    for i, file in enumerate(files, 1):
        click.echo(f"\n[{i}/{len(files)}] Processing: {file.name}")
        
        try:
            output = pipeline.process_from_file(str(file))
            pipeline.save_output(output, output_dir)
            success_count += 1
            click.echo(f"  ✓ Success: {len(output.structured_tasks)} tasks extracted")
        except Exception as e:
            error_count += 1
            click.echo(f"  ✗ Error: {e}", err=True)
            logger.exception(f"Error processing {file}")
    
    click.echo("\n" + "=" * 80)
    click.echo(f"Batch processing complete: {success_count} succeeded, {error_count} failed")
    click.echo("=" * 80)


@cli.command()
def info():
    """Display system information and configuration."""
    import sys
    import torch
    
    click.echo("Meeting Summary + Tasks System")
    click.echo("=" * 80)
    click.echo(f"Python version: {sys.version}")
    click.echo(f"PyTorch available: {torch.cuda.is_available()}")
    
    # Check for optional dependencies
    try:
        import torch_geometric
        click.echo(f"PyTorch Geometric: ✓ (version {torch_geometric.__version__})")
    except ImportError:
        click.echo("PyTorch Geometric: ✗ (GNN model not available)")
    
    try:
        import transformers
        click.echo(f"Transformers: ✓ (version {transformers.__version__})")
    except ImportError:
        click.echo("Transformers: ✗ (summarization will use extractive fallback)")
    
    try:
        import dateparser
        click.echo("Dateparser: ✓")
    except ImportError:
        click.echo("Dateparser: ✗ (due date parsing limited)")
    
    click.echo("=" * 80)


if __name__ == '__main__':
    cli()
