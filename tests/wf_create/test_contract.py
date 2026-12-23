from wf_create.core import contract


def test_contract_keeps_the_marks_saved_files_already_carry():
    marks = (contract.STAGE_KEY, contract.STAGE, contract.SOURCE_IMAGE_KEY, contract.CARD_KEY)

    assert marks == ("wf_stage", "create", "wf_source_image", "wf_card")


def test_contract_marks_the_meshes_made_by_retopology():
    assert contract.RETOPOLOGY_STAGE == "retopology"
    assert contract.HEAT_PAINT == "wf_create_heat"
