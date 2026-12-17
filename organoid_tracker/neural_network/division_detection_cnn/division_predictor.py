import json
import os
from typing import Tuple, NamedTuple, Iterable, List, Set, Callable

import keras
import numpy
import scipy.ndimage.filters
import skimage

from organoid_tracker.core import TimePoint
from organoid_tracker.core.experiment import Experiment
from organoid_tracker.core.image_loader import ImageChannel
from organoid_tracker.core.images import Image, Images
from organoid_tracker.core.position import Position
from organoid_tracker.core.position_collection import PositionCollection
from organoid_tracker.image_loading.builtin_merging_image_loaders import ChannelSummingImageLoader
from organoid_tracker.linking.nearby_position_finder import find_closest_n_positions
from organoid_tracker.neural_network import image_preloading
from organoid_tracker.neural_network.image_loading import fill_none_images_with_copies, extract_patch_array
from organoid_tracker.neural_network.image_preloading import ImagePreloader


class _PredictionPatch(NamedTuple):
    position: Position
    array: numpy.ndarray


def _split_into_patches(image_preloader: ImagePreloader, time_point: TimePoint, positions: Iterable[Position],
                        time_window: Tuple[int, int], *,
                        patch_shape_zyx_px: Tuple[int, int, int],
                        scale_factors_zyx: Tuple[float, float, float],
                        intensity_quantiles: Tuple[float, float],
                        tophat_mask: int) -> Iterable[_PredictionPatch]:
    """patch_shape_z needs to match what the model expect, and patch_shape_y and x should be a multiple of 32."""

    # Create a dictionary of all full images in the time window
    full_images = dict()
    for dt in range(time_window[0], time_window[1] + 1):
        time_point_dt = TimePoint(time_point.time_point_number() + dt)
        full_images[time_point_dt] = image_preloader.get_image(time_point_dt)
    time_point_image: Image = full_images.get(time_point)
    if time_point_image is None:
        return  # No image at the center time point
    fill_none_images_with_copies(full_images)  # If images are missing (start or end of movie), fill with nearest available image

    min_intensity = float(numpy.min([numpy.quantile(image.array, intensity_quantiles[0]) for image in full_images.values()]))
    max_intensity = float(numpy.max([numpy.quantile(image.array, intensity_quantiles[1]) for image in full_images.values()]))

    # Calculate patch shape in the input image pixels (instead of the pixels the model expects)
    patch_shape_zyx_image_px = (int(patch_shape_zyx_px[0] / scale_factors_zyx[0]),
                                int(patch_shape_zyx_px[1] / scale_factors_zyx[1]),
                                int(patch_shape_zyx_px[2] / scale_factors_zyx[2]))
    # Make the patches
    for position in positions:
        z_start = int(round(position.z - patch_shape_zyx_image_px[0] / 2))
        y_start = int(round(position.y - patch_shape_zyx_image_px[1] / 2))
        x_start = int(round(position.x - patch_shape_zyx_image_px[2] / 2))

        array = extract_patch_array(full_images, (z_start, y_start, x_start), patch_shape_zyx_image_px)

        # Normalize patch
        array /= (max_intensity - min_intensity)
        array -= min_intensity / (max_intensity - min_intensity)
        numpy.clip(array, 0.0, 1.0, out=array)

        # Background subtraction
        if tophat_mask > 0:
            background = scipy.ndimage.filters.gaussian_filter(array, (0, 2, 2, 0))
            background = scipy.ndimage.filters.minimum_filter(background, size=(1, tophat_mask, tophat_mask, 1))
            background = scipy.ndimage.filters.maximum_filter(background, size=(1, tophat_mask, tophat_mask, 1))

            array = array - background
            numpy.clip(array, 0.0, 1.0, out=array)

        yield _PredictionPatch(array=array, position=position)


class DivisionModel(NamedTuple):
    keras_model: keras.Model
    time_window: Tuple[int, int]
    patch_shape_zyx: Tuple[int, int, int]
    platt_scaling: float
    platt_intercept: float

    def _iterate_patches(self, image_preloader: ImagePreloader, positions: PositionCollection, *,
                         scale_factors_zyx: Tuple[float, float, float],
                         intensity_quantiles: Tuple[float, float],
                         tophat_mask: int = 0,
                         progress_callback: Callable[[float], None] = lambda _: None,
                         print_time_points: bool) -> Iterable[_PredictionPatch]:
        first_time_point = positions.first_time_point()
        last_time_point = positions.last_time_point()

        for time_point in positions.time_points():
            if print_time_points:
                print(time_point.time_point_number(), end="  ", flush=True)
            if progress_callback is not None:
                progress = ((time_point.time_point_number() - first_time_point.time_point_number())
                            / max(last_time_point.time_point_number() - first_time_point.time_point_number(), 1))
                progress_callback(progress)
            positions_of_time_point = positions.of_time_point(time_point)
            if len(positions_of_time_point) == 0:
                continue
            yield from _split_into_patches(image_preloader, time_point, positions_of_time_point, self.time_window,
                                           patch_shape_zyx_px=self.patch_shape_zyx,
                                           scale_factors_zyx=scale_factors_zyx,
                                           intensity_quantiles=intensity_quantiles,
                                           tophat_mask=tophat_mask)

    def predict_divisions(self, experiment: Experiment, *,
                          batch_size: int = 32,
                          image_channels: Set[ImageChannel] = None,
                          scale_factors_zyx: Tuple[float, float, float] = (1.0, 1.0, 1.0),
                          intensity_quantiles: Tuple[float, float] = (0.01, 0.99),
                          tophat_mask: int = 0,
                          print_time_points: bool = True,
                          progress_callback: Callable[[float], None] = lambda _: None,
                          use_threading: bool = True):
        """Predict division probabilities for all positions in the given experiment."""

        # Check if images were loaded
        if not experiment.images.image_loader().has_images():
            raise ValueError(
                f"No images were found for experiment \"{experiment.name}\". Please check the configuration file and make"
                f" sure that you have stored images at the specified location.")

        # Edit image channels if necessary
        if image_channels is None:
            image_channels = {ImageChannel(index_one=1)}

        # Create an image loader where the first channel is the one we want to use for predictions
        image_loader = experiment.images.image_loader()
        if image_channels != [ImageChannel(index_one=1)]:
            image_loader = ChannelSummingImageLoader(experiment.images.image_loader(), [image_channels])
        images = Images()
        images.image_loader(image_loader)
        images.offsets = experiment.images.offsets
        images.set_resolution(experiment.images.resolution())

        # Do predictions
        with (image_preloading.create_image_preloader(images, ImageChannel(index_zero=0), use_threading=use_threading,
              older_time_points_to_keep=-self.time_window[0] + self.time_window[1])
              as image_preloader):
            patch_list: List[_PredictionPatch] = list()
            for patch in self._iterate_patches(image_preloader, experiment.positions,
                                               scale_factors_zyx=scale_factors_zyx,
                                               intensity_quantiles=intensity_quantiles,
                                               tophat_mask=tophat_mask,
                                               progress_callback=progress_callback,
                                               print_time_points=print_time_points):
                patch_list.append(patch)
                if len(patch_list) == batch_size:
                    self._predict_batch(experiment, patch_list)
                    patch_list.clear()

            if len(patch_list) > 0:
                # Predict any remaining patches
                self._predict_batch(experiment, patch_list)


    def _predict_batch(self, experiment: Experiment, patch_list: List[_PredictionPatch]):
        # Create input array for model
        time_window_size = self.time_window[1] - self.time_window[0] + 1
        input_array = numpy.zeros((len(patch_list),
                                   self.patch_shape_zyx[0],
                                   self.patch_shape_zyx[1],
                                   self.patch_shape_zyx[2],
                                   time_window_size), dtype=numpy.float32)
        for i, patch in enumerate(patch_list):
            for j in range(time_window_size):
                input_array[i, :, :, :, j] = skimage.transform.resize(patch.array[:, :, :, j], self.patch_shape_zyx, order=0,
                                                                      clip=False, preserve_range=True, anti_aliasing=False)

        # Predict
        raw_predictions = keras.ops.convert_to_numpy(self.keras_model(input_array, training=False))
        raw_predictions = raw_predictions.flatten()

        # Apply Platt scaling
        eps = 10 ** -10
        likelihoods = self.platt_intercept + self.platt_scaling * (
                    numpy.log10(raw_predictions + eps) - numpy.log10(1 - raw_predictions + eps))
        scaled_predictions = (10 ** likelihoods) / (1 + 10 ** likelihoods)

        # Store predictions
        for i, patch in enumerate(patch_list):
            experiment.positions.set_position_data(patch.position, "division_probability", float(scaled_predictions[i]))
            experiment.positions.set_position_data(patch.position, "division_penalty", float(-likelihoods[i]))


def load_division_model(model_folder: str) -> DivisionModel:
    """Load a position prediction model from the given folder."""
    model_folder = os.path.abspath(model_folder)

    keras_model: keras.Model = keras.saving.load_model(os.path.join(model_folder, "model.keras"))

    # Set relevant parameters
    if not os.path.isfile(os.path.join(model_folder, "settings.json")):
        raise ValueError("Error: no settings.json found in model folder.")
    with open(os.path.join(model_folder, "settings.json")) as file_handle:
        json_contents = json.load(file_handle)
        if json_contents["type"] != "divisions":
            print("Error: model at " + model_folder + " is made for working with " + str(
                json_contents["type"]) + ", not divisions")
            exit(1)
        time_window = json_contents["time_window"]
        patch_shape_zyx = json_contents["patch_shape_zyx"]

        scaling = json_contents["platt_scaling"] if "platt_scaling" in json_contents else 1
        intercept = json_contents["platt_intercept"] if "platt_intercept" in json_contents else 0
        intercept = numpy.log10(numpy.exp(intercept))

    # Convert to tuples
    time_window = (int(time_window[0]), int(time_window[1]))
    patch_shape_zyx = (int(patch_shape_zyx[0]), int(patch_shape_zyx[1]), int(patch_shape_zyx[2]))

    return DivisionModel(keras_model=keras_model,
                         time_window=time_window,
                         patch_shape_zyx=patch_shape_zyx,
                         platt_scaling=scaling,
                         platt_intercept=intercept)


def remove_division_oversegmentation(experiment: Experiment, min_distance_dividing_um: float = 4.5):
    """Remove oversegmentation for dividing cells by setting a minimal distance for dividing cells. If two dividing
    cells are too close, they are replaced by a single cell in the middle position."""

    to_remove = []
    to_add = PositionCollection()

    for position in experiment.positions:

        # Check if cell is dividing
        division_probability = experiment.positions.get_position_data(position, data_name="division_probability")
        if division_probability is None or division_probability <= 0.5:
            continue

        # Find 6 closest neighbors
        neighbors = find_closest_n_positions(experiment.positions.of_time_point(position.time_point()),
                                             around=position, max_amount=6,
                                             resolution=experiment.images.resolution())
        for neighbor in neighbors:

            # Check if neighbor is also dividing and if the neighbor is within the range
            neighbor_division_probability = experiment.positions.get_position_data(neighbor, data_name="division_probability")
            if neighbor_division_probability is not None and neighbor_division_probability > 0.5:
                detection_range = 1.5 * min_distance_dividing_um
            else:
                detection_range = min_distance_dividing_um

            # If the division is oversegmented replace by one position in the middle
            if position.distance_um(neighbor, resolution=experiment.images.resolution()) < detection_range:

                if (position not in to_remove) and (neighbor not in to_remove):
                    add_position = Position(x=(position.x + neighbor.x) // 2,
                                            y=(position.y + neighbor.y) // 2,
                                            z=(position.z + neighbor.z) // 2,
                                            time_point=position.time_point())
                    to_add.add(add_position)

                    to_add.set_position_data(add_position, 'division_probability',
                                                           max(experiment.positions.get_position_data(
                                                               position, data_name="division_probability"),
                                                               experiment.positions.get_position_data(
                                                                   neighbor, data_name="division_probability")))
                    to_add.set_position_data(add_position, 'division_penalty',
                                                           min(experiment.positions.get_position_data(
                                                               position, data_name="division_penalty"),
                                                               experiment.positions.get_position_data(
                                                                   neighbor, data_name="division_penalty")))
                    # print(position)

                to_remove = to_remove + [position, neighbor]

        # Find closest neighbors at previous timepoint
        prev_time_point = TimePoint(position.time_point().time_point_number() - 1)
        neighbors = list(
            find_closest_n_positions(experiment.positions.of_time_point(prev_time_point), around=position,
                                     max_amount=6, resolution=experiment.images.resolution()))

        if len(neighbors) > 0:
            closest_neighbor = list(
                find_closest_n_positions(experiment.positions.of_time_point(prev_time_point), around=position,
                                         max_amount=1,
                                         resolution=experiment.images.resolution()))[0]
        else:
            closest_neighbor = None

        # Check for distances between cells in the previous frame
        for neighbor in neighbors:
            distance = position.distance_um(neighbor, resolution=experiment.images.resolution())

            # Remove oversegmentation in previous frame
            if (distance < min_distance_dividing_um) and (neighbor != closest_neighbor):
                to_remove = to_remove + [neighbor]

    # Adapt positions
    experiment.remove_positions(to_remove)
    experiment.positions.merge_data(PositionCollection(to_add))

    print(f'Division oversegmentations removed: {len(to_remove)}')
