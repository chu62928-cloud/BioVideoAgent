from biology_expert.review.recognition import landmark_verdict

def test_landmark_coverage_and_pixel_coordinates():
    criteria = [{"id": "outline"}, {"id": "junction"}]
    rows = [{"id": item["id"], "status": "PASS", "point": [.4, .7], "observation": "visible bend"} for item in criteria]
    def check(readings):
        return landmark_verdict(criteria, {"identity_recognized": True, "readings": readings})
    assert check(rows) == "PASS"
    assert check(rows[:1]) == "UNMEASURED"
    assert check([rows[0], rows[0]]) == "UNMEASURED"
    assert check([rows[0], rows[1] | {"point": [1.4, .6]}]) == "UNMEASURED"
    assert check([rows[0], rows[1] | {"status": "FAIL"}]) == "REVISE"
