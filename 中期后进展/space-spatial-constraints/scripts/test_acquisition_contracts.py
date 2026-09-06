import unittest
import uuid

from acquisition_contracts import ContractError, validate_request


class AcquisitionContractTests(unittest.TestCase):
    def request(self, count=1):
        return {
            "schema_version": "spatial_acquisition_request.v1",
            "request_id": str(uuid.uuid4()),
            "images": [
                {
                    "image_id": f"view-{index + 1:02d}",
                    "path": f"/tmp/view-{index + 1:02d}.png",
                    "sha256": f"{index + 1:064x}",
                }
                for index in range(count)
            ],
            "space_type": "airport_concourse",
        }

    def test_accepts_one_to_five_images_and_fills_defaults(self):
        for count in (1, 5):
            result = validate_request(self.request(count))
            self.assertEqual(len(result["images"]), count)
            self.assertEqual(result["engine_config"]["maximum_seeds"], 3)

    def test_rejects_zero_or_six_images(self):
        for count in (0, 6):
            with self.assertRaisesRegex(
                ContractError,
                "images_count_must_be_between_1_and_5",
            ):
                validate_request(self.request(count))

    def test_rejects_unknown_config_and_bad_hash(self):
        request = self.request()
        request["engine_config"] = {"invented": True}
        with self.assertRaisesRegex(ContractError, "unknown_fields"):
            validate_request(request)
        request = self.request()
        request["images"][0]["sha256"] = "BAD"
        with self.assertRaisesRegex(ContractError, "lowercase_sha256"):
            validate_request(request)

    def test_rejects_duplicate_image_ids(self):
        request = self.request(2)
        request["images"][1]["image_id"] = request["images"][0]["image_id"]
        with self.assertRaisesRegex(ContractError, "duplicate_image_id"):
            validate_request(request)


if __name__ == "__main__":
    unittest.main()
