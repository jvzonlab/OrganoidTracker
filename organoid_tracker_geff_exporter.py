import os

from organoid_tracker.config import ConfigFile
from organoid_tracker.imaging import io, geff_io, list_io

print("Hi! Configuration file is stored at " + ConfigFile.FILE_NAME)
config = ConfigFile("geff_export")

_tracks_files = config.get_or_prompt("tracking_files_(.aut separated_by_;)",
                                        "Please paste the paths here to the files.")

_min_time_point = int(config.get_or_default("min_time_point", str(1), store_in_defaults=True))
_max_time_point = int(config.get_or_default("max_time_point", str(9999), store_in_defaults=True))

_output_folder = config.get_or_default("output_folder", "geff_files")

config.save_and_exit_if_changed()

# because list_io changes working directory
_output_folder = os.path.abspath(_output_folder)

for file in _tracks_files.split(";"):

    file = file.removeprefix(" ")
    file = file.removeprefix("\n")

    if file.endswith(".aut"):
        print("Load experiment")
        experiment = io.load_data_file(file, _min_time_point, _max_time_point)

        file_name = file.removesuffix(".aut")
        file_name = file_name.split('/')[-1]

        print("start saving")
        geff_io.save_data_file(experiment, os.path.join(_output_folder, file_name + '.geff'))

    elif file.endswith(".autlist"):
        print("Load experiment")
        experiments = list_io.load_experiment_list_file(file)

        list_folder = file.removesuffix(".autlist")
        list_folder = list_folder.split('/')[-1]

        for experiment in experiments:
            file_name = experiment.name.get_save_name()
            print("start saving")
            print(os.path.join(_output_folder, list_folder, file_name + '.geff'))
            geff_io.save_data_file(experiment, os.path.join(_output_folder, list_folder, file_name + '.geff'))

    else:
        print("File " + file + " is not a .aut or .autlist file")

    print("Exported all tracks")
