import csv
from pytubefix import YouTube
import os
from moviepy.editor import VideoFileClip
import re
import argparse
import openpyxl

DEFAULT_XLSX_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "Dolosandklamczuch.xlsx")
DEFAULT_OUTPUT_FOLDER =  os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))),"datasets/dolos")

def time_to_seconds(time_str):
    parts = time_str.split(':')
    parts_int = [int(p) for p in parts]
    if len(parts_int) == 3:
        hours, minutes, seconds = parts_int
        return hours * 3600 + minutes * 60 + seconds
    elif len(parts_int) == 2:
        minutes, seconds = parts_int
        return minutes * 60 + seconds
    elif len(parts_int) == 3 and parts_int[2] == 0:
        minutes, seconds, _ = parts_int
        return minutes * 60 + seconds
    else:
        raise ValueError(f"Invalid time format: {time_str}. Expected MM:SS, HH:MM:SS, or MM:SS:00.")


def cut_youtube_fragments(xlsx_file, output_folder, game_show=None):
    if not os.path.exists(output_folder):
        os.makedirs(output_folder)
        print(f"Created folder: {output_folder}")

    try:
        workbook = openpyxl.load_workbook(xlsx_file)
        sheet = workbook.active

        header = [cell.value for cell in sheet[3]]
        print("Found columns in XLSX:")
        for col_name in header:
            print(f"- '{col_name}'")
        try:
            url_column_name = 'Video URL'
            filename_column_name = 'File name of the video clip'
            start_time_column_name = 'Start time in the episode'
            end_time_column_name = 'End time in the episode'
            game_show_column_name = 'Name of the game show'

            url_col = header.index(url_column_name) + 1
            filename_col = header.index(filename_column_name) + 1
            start_col = header.index(start_time_column_name) + 1
            end_col = header.index(end_time_column_name) + 1
            game_show_col = header.index(game_show_column_name) + 1 if game_show_column_name in header else None

        except ValueError as e:
            print(f"Error: Required column not found. Check names: {e}")
            return

        for row_index in range(4, sheet.max_row + 3):
            try:
                row_values = [cell.value for cell in sheet[row_index]]

                if game_show and game_show_col is not None and str(row_values[game_show_col - 1]).strip() != game_show:
                    continue

                video_url = str(row_values[url_col - 1]).strip()
                output_filename_base = str(row_values[filename_col - 1]).strip()
                start_time_str = str(row_values[start_col - 1]).strip()
                end_time_str = str(row_values[end_col - 1]).strip()

                try:
                    start_seconds = time_to_seconds(start_time_str)
                    end_seconds = time_to_seconds(end_time_str)
                except ValueError as e:
                    print(f"Warning: Invalid time in row {row_index}. Skipping.")
                    continue

                if start_seconds >= end_seconds:
                    print(f"Warning: Start >= end time in row {row_index}. Skipping.")
                    continue

                try:
                    yt = YouTube(video_url)
                    video_title = re.sub(r'[^\w\s-]', '', yt.title)
                    output_path = os.path.join(output_folder, f"{output_filename_base}.mp4")

                    print(f"Downloading and cutting: {yt.title} ({video_url}) from {start_time_str} to {end_time_str}...")

                    stream = yt.streams.filter(progressive=True, file_extension='mp4').order_by('resolution').desc().first()
                    if stream:
                        temp_filepath = stream.download(output_path=output_folder, filename="temp_video")
                        with VideoFileClip(temp_filepath) as video:
                            subclip = video.subclip(start_seconds, end_seconds)
                            subclip.write_videofile(output_path, codec="libx264", audio_codec="aac")
                        os.remove(temp_filepath)
                        print(f"Saved to: {output_path}")
                    else:
                        print(f"Error: No suitable stream found.")

                except Exception as e:
                    print(f"Error processing {video_url} in row {row_index}: {e}")

            except IndexError:
                print(f"Error: Incorrect column count in row {row_index}. Skipping.")
            except Exception as e:
                print(f"Unexpected error processing row {row_index}: {e}")

    except FileNotFoundError:
        print(f"Error: File '{xlsx_file}' not found.")
    except Exception as e:
        print(f"Error reading XLSX file: {e}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Cut YouTube video segments based on an XLSX file.")
    parser.add_argument("xlsx_file", nargs='?', default=DEFAULT_XLSX_PATH, help="Path to the XLSX file (default: Dolosandklamczuch.xlsx).")
    parser.add_argument("output_folder", nargs='?', default=DEFAULT_OUTPUT_FOLDER, help="Output folder path (default: datasets/dolos).")
    parser.add_argument("--game_show", default="Would I Lie To You", help="Optional: Filter by game show name.")

    args = parser.parse_args()

    cut_youtube_fragments(args.xlsx_file, args.output_folder, args.game_show)
    print("Processing complete.")